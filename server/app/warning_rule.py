"""Combine detector findings into an overall RealEye result (SRS 5.1.1, 5.3.3.49-5.3.3.58)."""

from . import config
from .schemas import (
    C2PAFinding,
    ClassifierFinding,
    SynthIDFinding,
)

# Results that count as a completed check. Invalid, unavailable, error, and not-applicable
# results do not count on their own. Neither does a missing credential: most images online have
# none, so finding none says nothing about how an image was made. An image the model can't score
# and that has no credentials is therefore unable to analyze, not inconclusive.
C2PA_COMPLETED = {
    "verified_ai_assertion",
    "verified_no_ai_assertion",
}

SYNTHID_COMPLETED = {
    "detected",
    "not_detected",
}

# Explanation sentences for each C2PA status on an image item. SynthID gets no sentence: no
# detector is available to outside apps, so its result is never shown to users.
C2PA_IMAGE_EXPLANATIONS = {
    "missing_credential": "No C2PA Content Credentials were found in this image.",
    "invalid_credential": "The image contains C2PA credentials that failed validation.",
    "unavailable": "C2PA inspection could not establish trusted provenance for this image.",
    "error": "C2PA inspection encountered an error.",
}

# How verified Content Credentials say an image was made, by IPTC digital source type
# (https://cv.iptc.org/newscodes/digitalsourcetype/). Each finishes "... say this image ...".
# All 20 codes in the vocabulary, including the retired minorHumanEdits, softwareImage and
# digitalArt, which older credentials may still use.
C2PA_SOURCE_DESCRIPTIONS = {
    "digitalCapture": "is a photo taken with a camera",
    "computationalCapture": "is a camera photo combined from several shots, as phones do for HDR",
    "negativeFilm": "is a scan of a film negative",
    "positiveFilm": "is a scan of a film slide",
    "print": "is a scan of a printed picture",
    "minorHumanEdits": "has minor edits by a person",
    "humanEdits": "was edited by a person, without generative AI",
    "algorithmicallyEnhanced": "was adjusted by software, such as sharpening, without generative AI",
    "softwareImage": "was made by computer software",
    "digitalArt": "was made by a person with digital tools",
    "digitalCreation": "was made by a person with digital tools, without generative AI",
    "dataDrivenMedia": "shows data, such as a chart or a scientific image",
    "trainedAlgorithmicMedia": "was made by generative AI",
    "algorithmicMedia": "was made by a computer program, without generative AI",
    "screenCapture": "is a screenshot",
    "virtualRecording": "is a recording of a virtual event",
    "composite": "combines several images",
    "compositeCapture": "combines several camera photos",
    "compositeSynthetic": "combines several images, including parts made by generative AI",
    "compositeWithTrainedAlgorithmicMedia": "was edited using generative AI",
}


def percent(value: float) -> str:
    """Format a 0-1 fraction as a whole percentage.

    Args:
        value: A fraction such as 0.8118.

    Returns:
        The percentage as text, such as "81%".
    """
    return f"{round(value * 100)}%"


def evaluate(
    classifier: ClassifierFinding,
    c2pa: C2PAFinding,
    synthid: SynthIDFinding,
    item_type: str = "text",
):
    """Decide one item's overall result from its three findings.

    Precedence (SRS 5.1.1, 5.3.3.49-5.3.3.58):
      warning            any trigger: estimate >= its threshold, a verified C2PA AI assertion,
                         or a detected SynthID watermark
      inconclusive       otherwise, if at least one check completed
      unable_to_analyze  otherwise
    conflict is true when another method triggered but the classifier estimate was below its
    threshold. It never changes the state (SRS 5.3.3.54).

    Args:
        classifier: The text or image model finding.
        c2pa: The C2PA Content Credentials finding.
        synthid: The SynthID watermark finding.
        item_type: "text" or "image", which decides how the explanation is worded.

    Returns:
        A tuple (overall_state, conflict, warning_evidence, explanation), where
        warning_evidence lists the methods that triggered ("classifier", "c2pa", "synthid").
    """
    classifier_done = classifier.status == "completed" and classifier.estimate is not None

    classifier_trigger = (
        classifier_done
        and classifier.threshold is not None
        and classifier.estimate >= classifier.threshold
    )

    # List every method that triggered a warning, in a fixed order.
    evidence = []

    if classifier_trigger:
        evidence.append("classifier")

    if c2pa.status == "verified_ai_assertion":
        evidence.append("c2pa")

    if synthid.status == "detected":
        evidence.append("synthid")

    completed = (
        classifier_done or c2pa.status in C2PA_COMPLETED or synthid.status in SYNTHID_COMPLETED
    )

    # Apply the precedence: warning, then inconclusive, then unable to analyze.
    if evidence:
        state = "warning"
    elif completed:
        state = "inconclusive"
    else:
        state = "unable_to_analyze"

    conflict = bool(evidence) and classifier_done and not classifier_trigger

    explanation = explain(item_type, classifier, c2pa, evidence)

    return state, conflict, evidence, explanation


def explain(
    item_type: str,
    classifier: ClassifierFinding,
    c2pa: C2PAFinding,
    evidence: list[str],
) -> str:
    """Build the plain-language explanation shown to users (SRS 5.3.3.56).

    Args:
        item_type: "text" or "image".
        classifier: The model finding.
        c2pa: The C2PA finding.
        evidence: The methods that triggered a warning.

    Returns:
        One or more sentences joined by spaces.
    """
    # Text is explained by its model estimate or the reason it was not analyzed; images by their
    # model estimate (or why there is none) and their C2PA result. SynthID is not mentioned.
    if item_type == "image":
        parts = explain_image_model(classifier, evidence) + explain_image_check(c2pa)
    else:
        parts = explain_text_check(classifier, evidence)

    return " ".join(parts)


def explain_estimate(classifier: ClassifierFinding, evidence: list[str]) -> str:
    """Compare a completed model estimate with its cutoff, in one sentence.

    Args:
        classifier: A completed model finding.
        evidence: The methods that triggered a warning.

    Returns:
        The sentence.
    """
    side = "at or above" if "classifier" in evidence else "below"
    return (
        f"The model estimate ({percent(classifier.estimate)}) is {side} the AI cutoff "
        f"({percent(classifier.threshold)})."
    )


def explain_image_model(classifier: ClassifierFinding, evidence: list[str]) -> list[str]:
    """Explain an image item's model estimate, or why the image was not scored.

    Args:
        classifier: The image model finding.
        evidence: The methods that triggered a warning.

    Returns:
        One sentence, or none for an image that failed validation (its error is the explanation).
    """
    if classifier.status == "completed" and classifier.estimate is not None:
        return [explain_estimate(classifier, evidence)]
    if classifier.reason == "size":
        return [
            "Not scored by the image model: the image is smaller than "
            f"{config.MIN_IMAGE_MODEL_SIDE} pixels on its shorter side."
        ]
    if classifier.status == "error":
        return ["Not scored: the image model is not available on the server right now."]
    return []


def explain_image_check(c2pa: C2PAFinding) -> list[str]:
    """Explain an image item's C2PA result.

    Args:
        c2pa: The C2PA finding.

    Returns:
        One sentence, or none for a status with nothing to say (not_applicable).
    """
    if c2pa.status in C2PA_IMAGE_EXPLANATIONS:
        return [C2PA_IMAGE_EXPLANATIONS[c2pa.status]]
    if c2pa.status in ("verified_ai_assertion", "verified_no_ai_assertion"):
        return [explain_source_type(c2pa)]
    return []


def explain_source_type(c2pa: C2PAFinding) -> str:
    """Say how an image's verified Content Credentials say it was made.

    Args:
        c2pa: A verified C2PA finding.

    Returns:
        One sentence.
    """
    if c2pa.source_type is None:
        return "This image has verified Content Credentials, but they don't say how it was made."
    if c2pa.source_type not in C2PA_SOURCE_DESCRIPTIONS:
        return (
            "This image has verified Content Credentials with a source type RealEye doesn't "
            f"recognize ({c2pa.source_type})."
        )
    return (
        f"Verified Content Credentials say this image {C2PA_SOURCE_DESCRIPTIONS[c2pa.source_type]}."
    )


def explain_text_check(classifier: ClassifierFinding, evidence: list[str]) -> list[str]:
    """Explain a text item's model estimate, or why the text was not analyzed.

    Args:
        classifier: The text model finding.
        evidence: The methods that triggered a warning.

    Returns:
        One or two sentences.
    """
    parts = []

    # A completed estimate is compared with the cutoff; otherwise give the reason it is missing.
    if classifier.status == "completed" and classifier.estimate is not None:
        parts.append(explain_estimate(classifier, evidence))

        # The model reads only the first part of long texts; say so when that happened.
        if (
            classifier.analyzed_chars
            and classifier.total_chars
            and classifier.analyzed_chars < classifier.total_chars
        ):
            parts.append(
                f"This estimate is based on the first "
                f"{classifier.analyzed_chars:,} of "
                f"{classifier.total_chars:,} characters."
            )

    elif classifier.reason == "length":
        parts.append(
            f"Not analyzed: the text has "
            f"{classifier.total_chars:,} characters, "
            "and RealEye analyzes text of "
            f"{config.MIN_TEXT_CHARS:,} to {config.MAX_TEXT_CHARS:,} characters."
        )

    elif classifier.reason == "language":
        parts.append("Not analyzed: the text does not appear to be English.")

    else:
        parts.append("Not analyzed: the text model is not available on the server right now.")

    return parts
