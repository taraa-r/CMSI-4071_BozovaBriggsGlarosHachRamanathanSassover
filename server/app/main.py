"""RealEye API: GET /health and POST /analyze (see docs/api-contract.md).

Start it from the server folder with:
    .venv/bin/python -m uvicorn app.main:app --reload

POST /analyze takes up to 10 text or image items. Each item goes through its own checks:
  text   -> length and English checks -> text model (text_classifier.py)
  image  -> image limits (image_validation.py) -> C2PA and SynthID (detector_runner.py)
Then warning_rule.py combines each item's findings into one overall result.
"""

import logging
import re
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from . import config
from .detector_runner import run_image_detectors
from .errors import error_response, register_error_handling
from .image_validation import validate_image
from .language import LanguageChecker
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the text model and language detector once, when the server starts.

    If the model folder is missing the server still starts: /health reports
    model_loaded: false, and text items cannot be analyzed.
    """
    app.state.text_classifier = TextClassifier.try_load(config.TEXT_MODEL_DIR)
    app.state.language = LanguageChecker()
    yield


app = FastAPI(title="RealEye API", lifespan=lifespan)

# Browsers may call the API only from the RealEye extension (any unpacked extension id, which is
# 32 letters a-p) or from the API's own docs page.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_origin_regex=r"chrome-extension://[a-p]{32}",
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

# The 16 MiB size limit and the JSON error format (errors.py).
register_error_handling(app)


@app.get("/health")
def health():
    """Report whether the server is up and which text model and warning rule it uses."""
    classifier = app.state.text_classifier
    return {
        "status": "ok",
        "model_loaded": classifier is not None,
        "model_version": (classifier.version if classifier else None),
        "rule_version": config.RULE_VERSION,
    }


def normalize(text: str) -> str:
    """Collapse whitespace the same way the training data was cleaned (ml/text/mage.py)."""
    return re.sub(r"\s+", " ", text).strip()


def classify_texts(items: list[AnalyzeItem]) -> dict:
    """Return the classifier finding for each text item, keyed by item_id.

    A text is scored only if it is 200-5,000 characters after normalizing (SRS 5.5.3) and
    English (SRS 5.3.3.71); otherwise it is "unsupported" with the reason. All scorable texts go
    to the model in one batch.
    """
    classifier = app.state.text_classifier
    findings, to_score = {}, []

    for item in items:
        text = normalize(item.text or "")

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

    if to_score:
        try:
            predictions = classifier.predict([text for _, text in to_score])
        except Exception:
            logging.getLogger("realeye").exception("Text inference failed")
            predictions = None

        for i, (item_id, _) in enumerate(to_score):
            if predictions is None:
                findings[item_id] = ClassifierFinding(status="error")
                continue

            p = predictions[i]
            findings[item_id] = ClassifierFinding(
                status="completed",
                estimate=p.estimate,
                label=p.label,
                threshold=classifier.cutoff,
                model_version=classifier.version,
                analyzed_chars=p.analyzed_chars,
                total_chars=p.total_chars,
            )

    return findings


def item_result(
    item: AnalyzeItem,
    classifier: ClassifierFinding,
    image_error: str | None = None,
    c2pa_status: str | None = None,
    synthid_status: str | None = None,
) -> ItemResult:
    """Combine one item's findings into its result.

    C2PA and SynthID do not apply to text. An image that failed validation (image_error) is
    "unable to analyze", with the reason as its explanation (SRS 5.5.3).
    """
    if item.type == "text":
        c2pa = C2PAFinding(status="not_applicable")
        synthid = SynthIDFinding(status="not_applicable")
    else:
        c2pa = C2PAFinding(status=c2pa_status or "unavailable")
        synthid = SynthIDFinding(status=synthid_status or "unavailable")

    state, conflict, evidence, explanation = evaluate(classifier, c2pa, synthid)

    limitations = [config.LIMITATION]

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


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(body: AnalyzeRequest, request: Request):
    """Analyze a batch of up to 10 text and image items and return one result per item.

    Errors: 429 over the rate limit (SRS 5.3.3.73), 400 for an empty request (SRS 5.3.3.3),
    and 400 when no item could be analyzed (SRS 5.3.3.19). Invalid requests get 422 and bodies
    over 16 MiB get 413 before this function runs (errors.py).
    """
    # Check the request limit before running detectors.
    rate_limit_response = check_rate_limit(request)

    if rate_limit_response is not None:
        return rate_limit_response

    if not body.items:
        return error_response(
            400,
            "no_items",
            "The request contains no items to analyze.",
        )

    text_findings = classify_texts([item for item in body.items if item.type == "text"])

    results = []

    # Track images that pass validation.
    valid_image_count = 0

    for item in body.items:
        if item.type == "text":
            classifier = text_findings[item.item_id]
            results.append(item_result(item, classifier))
            continue

        # Validate the image before running detectors (SRS 5.5.3).
        image_bytes, image_error = validate_image(
            item.image_base64,
            item.mime_type,
        )

        # The image model is not connected yet, so images get no classifier estimate.
        classifier = ClassifierFinding(
            status="unsupported",
            reason="not_available",
        )

        if image_error is not None:
            results.append(
                item_result(
                    item,
                    classifier,
                    image_error=image_error,
                )
            )
            continue

        # This image passed validation.
        valid_image_count += 1

        # Run C2PA and SynthID checks concurrently.
        c2pa_status, synthid_status = run_image_detectors(
            image_bytes,
            item.mime_type,
        )

        results.append(
            item_result(
                item,
                classifier,
                c2pa_status=c2pa_status,
                synthid_status=synthid_status,
            )
        )

    # A valid image can be processed even when detectors
    # return unavailable or inconclusive.
    #
    # Text items count only when classification completed.
    analyzable = valid_image_count > 0 or any(
        result.classifier.status == "completed" for result in results
    )

    if not analyzable:
        return error_response(
            400,
            "no_analyzable_items",
            "None of the submitted items could be analyzed.",
        )

    return AnalyzeResponse(
        scan_id=body.scan_id,
        rule_version=config.RULE_VERSION,
        results=results,
    )
