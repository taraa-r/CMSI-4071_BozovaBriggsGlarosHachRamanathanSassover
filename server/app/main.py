"""RealEye API: GET /health and POST /analyze (see docs/api-contract.md).

Start it from the server folder with:
    .venv/bin/python -m uvicorn app.main:app --reload

POST /analyze takes up to 10 text or image items. Each item goes through its own checks:
  text   -> length and English checks -> text model (text_classifier.py)
  image  -> image limits (image_validation.py) -> C2PA and SynthID (detector_runner.py)
            -> size check -> image model (image_classifier.py)
Then warning_rule.py combines each item's findings into one overall result.

Both models are downloaded from Hugging Face the first time the server starts (model_files.py).
"""

import logging
import re
from contextlib import asynccontextmanager
from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from . import config
from .detector_runner import run_image_detectors
from .errors import error_response, register_error_handling
from .image_classifier import ImageClassifier
from .image_preprocess import shorter_side
from .image_validation import validate_image
from .language import LanguageChecker
from .model_files import resolve_model_dir
from .rate_limit import check_rate_limit
from .schemas import (
    AnalyzeItem,
    AnalyzeRequest,
    AnalyzeResponse,
    C2PAFinding,
    ClassifierFinding,
    ItemResult,
    SynthIDFinding,
)
from .text_classifier import TextClassifier
from .warning_rule import evaluate

logging.basicConfig(level=logging.INFO)


def model_dir(local_dir, repo: str, revision: str, version: str):
    """Find a model's folder (model_files.py), or fall back to local_dir if the download fails.

    The fallback folder may not exist; the model class's try_load() then logs why and returns
    None, so the server still starts.

    Args:
        local_dir: The local model folder setting.
        repo: The Hugging Face repo.
        revision: The repo commit to download.
        version: The model folder's name in the repo.

    Returns:
        The folder to load the model from.
    """
    try:
        return resolve_model_dir(local_dir, repo, revision, version)
    except Exception as error:  # no network, wrong repo or revision
        logging.getLogger("realeye").warning("Could not download %s: %s", version, error)
        return local_dir


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the text and image models and the language detector once, when the server starts.

    If a model cannot be loaded the server still starts: /health reports it as not loaded, and
    items that need it get an "error" classifier finding.

    Side effect: stores the classifiers and language checker on app.state.

    Args:
        app: The FastAPI app.
    """
    app.state.text_classifier = TextClassifier.try_load(
        model_dir(
            config.TEXT_MODEL_DIR,
            config.TEXT_MODEL_REPO,
            config.TEXT_MODEL_REVISION,
            config.TEXT_MODEL_VERSION,
        )
    )
    app.state.image_classifier = ImageClassifier.try_load(
        model_dir(
            config.IMAGE_MODEL_DIR,
            config.IMAGE_MODEL_REPO,
            config.IMAGE_MODEL_REVISION,
            config.IMAGE_MODEL_VERSION,
        )
    )
    app.state.language = LanguageChecker()
    yield


app = FastAPI(title="RealEye API", lifespan=lifespan)

# Browsers may call the API only from the RealEye extension (any unpacked extension id, which is
# 32 letters a-p) or from the API's own docs page.
DOCS_PAGE_ORIGINS = ["http://127.0.0.1:8000", "http://localhost:8000"]
EXTENSION_ORIGIN_PATTERN = r"chrome-extension://[a-p]{32}"
app.add_middleware(
    CORSMiddleware,
    allow_origins=DOCS_PAGE_ORIGINS,
    allow_origin_regex=EXTENSION_ORIGIN_PATTERN,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

# The 16 MiB size limit and the JSON error format (errors.py).
register_error_handling(app)


@app.get("/health")
def health():
    """Report whether the server is up and which models and warning rule it uses.

    Returns:
        status; model_loaded and model_version for the text model; image_model_loaded and
        image_model_version for the image model (versions are None when not loaded); and
        rule_version.
    """
    text_classifier = app.state.text_classifier
    image_classifier = app.state.image_classifier
    return {
        "status": "ok",
        "model_loaded": text_classifier is not None,
        "model_version": (text_classifier.version if text_classifier else None),
        "image_model_loaded": image_classifier is not None,
        "image_model_version": (image_classifier.version if image_classifier else None),
        "rule_version": config.RULE_VERSION,
    }


def normalize(text: str) -> str:
    """Collapse whitespace the same way the training data was cleaned (ml/text/mage.py).

    Args:
        text: The text as sent by the extension.

    Returns:
        The text with each run of whitespace replaced by one space, and trimmed.
    """
    return re.sub(r"\s+", " ", text).strip()


def classify_texts(items: list[AnalyzeItem]) -> dict:
    """Return the classifier finding for each text item, keyed by item_id.

    A text is scored only if it is 200-5,000 characters after normalizing (SRS 5.5.3) and
    English (SRS 5.3.3.71); otherwise it is "unsupported" with the reason. All scorable texts go
    to the model in one batch.

    Args:
        items: The text items of one request.

    Returns:
        A dict from item_id to ClassifierFinding. Model failures are logged and give "error"
        findings; nothing is raised.
    """
    classifier = app.state.text_classifier
    findings, to_score = {}, []

    # Check each text's length and language; keep the ones the model can score.
    for item in items:
        text = normalize(item.text or "")

        # Too short or too long, not English, no model, or ready to score.
        if not (config.MIN_TEXT_CHARS <= len(text) <= config.MAX_TEXT_CHARS):
            findings[item.item_id] = ClassifierFinding(
                status="unsupported",
                reason="length",
                total_chars=len(text),
            )
        elif not app.state.language.is_english(text):
            findings[item.item_id] = ClassifierFinding(
                status="unsupported",
                reason="language",
                total_chars=len(text),
            )
        elif classifier is None:
            # The model folder was missing at startup.
            findings[item.item_id] = ClassifierFinding(status="error")
        else:
            to_score.append((item.item_id, text))

    # Score all scorable texts at once.
    if to_score:
        try:
            predictions = classifier.predict([text for _, text in to_score])
        except Exception:
            logging.getLogger("realeye").exception("Text inference failed")
            predictions = None

        # Record each text's prediction, or an error for all of them if the model failed.
        for i, (item_id, _) in enumerate(to_score):
            # The model failed: every text in the batch gets an error.
            if predictions is None:
                findings[item_id] = ClassifierFinding(status="error")
            else:
                prediction = predictions[i]
                findings[item_id] = ClassifierFinding(
                    status="completed",
                    estimate=prediction.estimate,
                    label=prediction.label,
                    threshold=classifier.cutoff,
                    model_version=classifier.version,
                    analyzed_chars=prediction.analyzed_chars,
                    total_chars=prediction.total_chars,
                )

    return findings


def item_result(
    item: AnalyzeItem,
    classifier: ClassifierFinding,
    image_error: str | None = None,
    c2pa: C2PAFinding | None = None,
    synthid_status: str | None = None,
) -> ItemResult:
    """Combine one item's findings into its result.

    C2PA and SynthID do not apply to text. An image that failed validation (image_error) is
    "unable to analyze", with the reason as its explanation (SRS 5.5.3).

    Args:
        item: The submitted item.
        classifier: Its model finding.
        image_error: Why the image failed validation, or None.
        c2pa: The C2PA finding for a valid image.
        synthid_status: The SynthID result for a valid image.

    Returns:
        The item's result.
    """
    # Provenance checks apply only to images.
    if item.type == "text":
        c2pa = C2PAFinding(status="not_applicable")
        synthid = SynthIDFinding(status="not_applicable")
    else:
        c2pa = c2pa or C2PAFinding(status="unavailable")
        synthid = SynthIDFinding(status=synthid_status or "unavailable")

    state, conflict, evidence, explanation = evaluate(classifier, c2pa, synthid, item.type)

    limitations = [config.LIMITATION]

    # A rejected image overrides the rule's result.
    if image_error is not None:
        state = "unable_to_analyze"
        conflict = False
        evidence = []
        explanation = f"Unsupported image: {image_error}"
        limitations.append(image_error)

    return ItemResult(
        item_id=item.item_id,
        type=item.type,
        overall_state=state,
        conflict=conflict,
        warning_evidence=evidence,
        classifier=classifier,
        c2pa=c2pa,
        synthid=synthid,
        limitations=limitations,
        explanation=explanation,
    )


def check_image(
    item: AnalyzeItem,
) -> tuple[bytes | None, str | None, C2PAFinding | None, str | None]:
    """Validate one image item and, if it is valid, run C2PA and SynthID on its original bytes.

    Args:
        item: An image item.

    Returns:
        (image_bytes, image_error, c2pa, synthid_status). A rejected image has
        image_bytes None and the reason in image_error; a valid one has image_error None.
    """
    # Validate the image before running detectors (SRS 5.5.3).
    image_bytes, image_error = validate_image(item.image_base64, item.mime_type)
    if image_error is not None:
        return None, image_error, None, None

    # Run C2PA and SynthID checks concurrently.
    c2pa, synthid_status = run_image_detectors(image_bytes, item.mime_type)
    return image_bytes, None, c2pa, synthid_status


def classify_images(images: dict[str, bytes]) -> dict:
    """Return the image-model finding for each valid image, keyed by item_id.

    An image is scored only if its shorter side is at least 288 px, the smallest size the model
    was tested on; otherwise it is "unsupported" with reason "size". All scorable images go to
    the model in one batch.

    Args:
        images: The valid images' original bytes, keyed by item_id.

    Returns:
        A dict from item_id to ClassifierFinding. Model failures are logged and give "error"
        findings; nothing is raised.
    """
    classifier = app.state.image_classifier
    findings, to_score = {}, []

    # Check each image's size; keep the ones the model can score.
    for item_id, data in images.items():
        if shorter_side(data) < config.MIN_IMAGE_MODEL_SIDE:
            findings[item_id] = ClassifierFinding(status="unsupported", reason="size")
        elif classifier is None:
            # The model could not be loaded at startup.
            findings[item_id] = ClassifierFinding(status="error")
        else:
            to_score.append((item_id, data))

    # Score all scorable images at once.
    if to_score:
        try:
            predictions = classifier.predict([data for _, data in to_score])
        except Exception:
            logging.getLogger("realeye").exception("Image inference failed")
            predictions = None

        # Record each image's prediction, or an error for all of them if the model failed.
        for i, (item_id, _) in enumerate(to_score):
            if predictions is None:
                findings[item_id] = ClassifierFinding(status="error")
            else:
                findings[item_id] = ClassifierFinding(
                    status="completed",
                    estimate=predictions[i].estimate,
                    label=predictions[i].label,
                    threshold=classifier.cutoff,
                    model_version=classifier.version,
                )

    return findings


def build_results(
    items: list[AnalyzeItem],
    text_findings: dict,
    checked_images: dict,
    image_findings: dict,
) -> tuple[list[ItemResult], int]:
    """Combine each item's findings into its result, in request order.

    Args:
        items: The request's items.
        text_findings: Text items' classifier findings, keyed by item_id (classify_texts).
        checked_images: Image items' check_image results, keyed by item_id.
        image_findings: Valid images' classifier findings, keyed by item_id (classify_images).

    Returns:
        (results, valid_image_count): one result per item, and how many images passed
        validation.
    """
    results = []
    valid_image_count = 0

    # Text items use their text finding; images use their checks, unless validation rejected them.
    for item in items:
        if item.type == "text":
            results.append(item_result(item, text_findings[item.item_id]))
            continue

        _, image_error, c2pa, synthid_status = checked_images[item.item_id]
        if image_error is not None:
            # A rejected image is not given to the model; it gets an "unable to analyze" result.
            classifier = ClassifierFinding(status="unsupported")
            results.append(item_result(item, classifier, image_error=image_error))
        else:
            results.append(
                item_result(
                    item,
                    image_findings[item.item_id],
                    c2pa=c2pa,
                    synthid_status=synthid_status,
                )
            )
            valid_image_count += 1

    return results, valid_image_count


def unanalyzable_error(items: list[AnalyzeItem], results: list[ItemResult], valid_image_count: int):
    """Return the error response for a request in which nothing could be analyzed.

    A valid image counts as analyzed even when its detectors return unavailable or
    inconclusive. A text item counts only when classification completed.

    Args:
        items: The request's items.
        results: Their results (build_results).
        valid_image_count: How many images passed validation.

    Returns:
        None if at least one item was analyzed. Otherwise 503 model_unavailable when the text
        model isn't loaded and the request has text, so the extension doesn't blame the text
        itself, or else 400 no_analyzable_items (SRS 5.3.3.19).
    """
    analyzable = valid_image_count > 0 or any(
        result.classifier.status == "completed" for result in results
    )
    if analyzable:
        return None

    # The text model failed to download or load at startup.
    has_text = any(item.type == "text" for item in items)
    if has_text and app.state.text_classifier is None:
        return error_response(
            HTTPStatus.SERVICE_UNAVAILABLE,
            "model_unavailable",
            "The text model is not loaded on the server.",
        )

    return error_response(
        HTTPStatus.BAD_REQUEST,
        "no_analyzable_items",
        "None of the submitted items could be analyzed.",
    )


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(body: AnalyzeRequest, request: Request):
    """Analyze a batch of up to 10 text and image items and return one result per item.

    Invalid requests get 422 and bodies over 16 MiB get 413 before this function runs
    (errors.py).

    Args:
        body: The validated request body.
        request: The raw request, used for the caller's IP address.

    Returns:
        The results, in the same order as the items, or an error response: 429 over the rate
        limit (SRS 5.3.3.73), 400 for an empty request (SRS 5.3.3.3), 503 when no item could be
        analyzed because the text model isn't loaded, and 400 when no item could be analyzed for
        another reason (SRS 5.3.3.19).
    """
    # Check the request limit before running detectors.
    rate_limit_response = check_rate_limit(request)
    if rate_limit_response is not None:
        return rate_limit_response

    # An empty request has nothing to analyze (SRS 5.3.3.3).
    if not body.items:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "no_items",
            "The request contains no items to analyze.",
        )

    text_findings = classify_texts([item for item in body.items if item.type == "text"])

    # Validate each image and run its C2PA and SynthID checks, then score the valid images in
    # one batch.
    checked_images = {
        item.item_id: check_image(item) for item in body.items if item.type == "image"
    }
    image_findings = classify_images(
        {
            item_id: image_bytes
            for item_id, (image_bytes, image_error, _, _) in checked_images.items()
            if image_error is None
        }
    )

    results, valid_image_count = build_results(
        body.items, text_findings, checked_images, image_findings
    )
    error = unanalyzable_error(body.items, results, valid_image_count)
    if error is not None:
        return error

    return AnalyzeResponse(
        scan_id=body.scan_id,
        rule_version=config.RULE_VERSION,
        results=results,
    )
