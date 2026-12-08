"""Combine detector findings into an overall RealEye result (SRS 5.1.1, 5.3.3.49-5.3.3.58)."""

from . import config
from .schemas import (
    C2PAFinding,
    ClassifierFinding,
    SynthIDFinding,
)

# Results that count as a completed check. Invalid, unavailable, error, and not-applicable
# results do not count on their own.
C2PA_COMPLETED = {
    "verified_ai_assertion",
    "verified_no_ai_assertion",
    "missing_credential",
}

SYNTHID_COMPLETED = {
    "detected",
    "not_detected",
}

# Explanation sentences for each C2PA and SynthID status on an image item.
C2PA_IMAGE_EXPLANATIONS = {
    "missing_credential": "No C2PA Content Credentials were found in this image.",
    "invalid_credential": "The image contains C2PA credentials that failed validation.",
    "unavailable": "C2PA inspection could not establish trusted provenance for this image.",
    "error": "C2PA inspection encountered an error.",
}

SYNTHID_IMAGE_EXPLANATIONS = {
    "unavailable": "SynthID detection is not currently available.",
    "error": "SynthID detection encountered an error.",
    "not_detected": "No SynthID watermark was detected.",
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

    explanation = explain(item_type, classifier, c2pa, synthid, evidence)

    return state, conflict, evidence, explanation


def explain(
    item_type: str,
    classifier: ClassifierFinding,
    c2pa: C2PAFinding,
    synthid: SynthIDFinding,
    evidence: list[str],
) -> str:
    """Build the plain-language explanation shown to users (SRS 5.3.3.56).

    Args:
        item_type: "text" or "image".
        classifier: The model finding.
        c2pa: The C2PA finding.
        synthid: The SynthID finding.
        evidence: The methods that triggered a warning.

    Returns:
        One or more sentences joined by spaces.
    """
    # Text is explained by its model estimate or the reason it was not analyzed; images by their
    # model estimate (or why there is none) and their C2PA and SynthID results.
    if item_type == "image":
        parts = explain_image_model(classifier, evidence) + explain_image_checks(c2pa, synthid)
    else:
        parts = explain_text_check(classifier, evidence)

    # Mention the provenance methods that triggered the warning.
    if "c2pa" in evidence:
        parts.append("Verified content credentials indicate AI-generated content.")

    if "synthid" in evidence:
        parts.append("A SynthID watermark was detected.")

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


def explain_image_checks(c2pa: C2PAFinding, synthid: SynthIDFinding) -> list[str]:
    """Explain an image item's C2PA and SynthID results.

    Args:
        c2pa: The C2PA finding.
        synthid: The SynthID finding.

    Returns:
        Zero, one or two sentences. Statuses with nothing to say (such as a verified
        assertion, which is explained separately as evidence) add no sentence.
    """
    parts = []

    # Add a sentence for each status that has one.
    if c2pa.status in C2PA_IMAGE_EXPLANATIONS:
        parts.append(C2PA_IMAGE_EXPLANATIONS[c2pa.status])

    if synthid.status in SYNTHID_IMAGE_EXPLANATIONS:
        parts.append(SYNTHID_IMAGE_EXPLANATIONS[synthid.status])

    return parts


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
