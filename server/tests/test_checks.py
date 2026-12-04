"""Unit tests for the warning rule and the image checks (no server needed)."""

import base64

import pytest
from conftest import image_bytes

from app.image_validation import validate_image
from app.schemas import C2PAFinding, ClassifierFinding, SynthIDFinding
from app.warning_rule import evaluate

COMPLETED = ClassifierFinding(status="completed", estimate=0.9, threshold=0.8)
BELOW = ClassifierFinding(status="completed", estimate=0.5, threshold=0.8)
NO_TEXT_MODEL = ClassifierFinding(status="unsupported", reason="not_available")


@pytest.mark.parametrize(
    ("classifier", "c2pa", "synthid", "state", "conflict", "evidence"),
    [
        (COMPLETED, "not_applicable", "not_applicable", "warning", False, ["classifier"]),
        (BELOW, "not_applicable", "not_applicable", "inconclusive", False, []),
        (BELOW, "verified_ai_assertion", "unavailable", "warning", True, ["c2pa"]),
        (NO_TEXT_MODEL, "missing_credential", "unavailable", "inconclusive", False, []),
        (NO_TEXT_MODEL, "invalid_credential", "unavailable", "unable_to_analyze", False, []),
        (NO_TEXT_MODEL, "unavailable", "detected", "warning", False, ["synthid"]),
    ],
)
def test_warning_rule(classifier, c2pa, synthid, state, conflict, evidence):
    """SRS 5.1.1: warning beats inconclusive beats unable to analyze."""
    result = evaluate(classifier, C2PAFinding(status=c2pa), SynthIDFinding(status=synthid))
    assert result[:3] == (state, conflict, evidence)


def encode(data):
    return base64.b64encode(data).decode()


def test_valid_images_pass():
    """Small JPEG, PNG and WebP images pass validation unchanged."""
    # Each supported format, with its matching MIME type.
    for fmt, mime_type in [("JPEG", "image/jpeg"), ("PNG", "image/png"), ("WEBP", "image/webp")]:
        data = image_bytes(fmt)
        assert validate_image(encode(data), mime_type) == (data, None)


@pytest.mark.parametrize(
    ("data", "mime_type", "reason"),
    [
        (image_bytes("GIF"), "image/png", "Unsupported image format."),
        (image_bytes("PNG"), "image/jpeg", "Image MIME type does not match its content."),
        (
            image_bytes(size=(31, 64)),
            "image/jpeg",
            "Image dimensions must be between 32 and 4096 pixels per side.",
        ),
        (
            image_bytes(size=(4097, 64)),
            "image/jpeg",
            "Image dimensions must be between 32 and 4096 pixels per side.",
        ),
        (image_bytes(size=(4096, 4096)), "image/jpeg", "Image exceeds the 16 million pixel limit."),
        (b"0" * (10 * 1024 * 1024 + 1), "image/jpeg", "Image exceeds the 10 MiB limit."),
        (image_bytes()[:200], "image/jpeg", "Invalid or corrupted image data."),
    ],
)
def test_invalid_images_are_rejected_with_a_reason(data, mime_type, reason):
    """SRS 5.5.3 image limits."""
    assert validate_image(encode(data), mime_type) == (None, reason)


def test_invalid_base64_is_rejected():
    assert validate_image("@@@notbase64", "image/jpeg") == (None, "Invalid base64 image data.")
