"""Unit tests for the warning rule and the image checks (no server needed)."""

import base64
import io

import pytest
from conftest import image_bytes
from PIL import Image

from app import model_files
from app.image_preprocess import normalize_image, shorter_side
from app.image_validation import validate_image
from app.schemas import C2PAFinding, ClassifierFinding, SynthIDFinding
from app.warning_rule import evaluate

COMPLETED = ClassifierFinding(status="completed", estimate=0.9, threshold=0.8)
BELOW = ClassifierFinding(status="completed", estimate=0.5, threshold=0.8)
NO_IMAGE_SCORE = ClassifierFinding(status="unsupported", reason="size")


@pytest.mark.parametrize(
    ("classifier", "c2pa", "synthid", "state", "conflict", "evidence"),
    [
        (COMPLETED, "not_applicable", "not_applicable", "warning", False, ["classifier"]),
        (BELOW, "not_applicable", "not_applicable", "inconclusive", False, []),
        (BELOW, "verified_ai_assertion", "unavailable", "warning", True, ["c2pa"]),
        (NO_IMAGE_SCORE, "missing_credential", "unavailable", "unable_to_analyze", False, []),
        (NO_IMAGE_SCORE, "verified_no_ai_assertion", "unavailable", "inconclusive", False, []),
        (BELOW, "missing_credential", "unavailable", "inconclusive", False, []),
        (NO_IMAGE_SCORE, "invalid_credential", "unavailable", "unable_to_analyze", False, []),
        (NO_IMAGE_SCORE, "unavailable", "detected", "warning", False, ["synthid"]),
    ],
)
def test_warning_rule(classifier, c2pa, synthid, state, conflict, evidence):
    """SRS 5.1.1: warning beats inconclusive beats unable to analyze."""
    result = evaluate(classifier, C2PAFinding(status=c2pa), SynthIDFinding(status=synthid))
    assert result[:3] == (state, conflict, evidence)


def test_image_explanation_covers_the_model_and_the_provenance_checks():
    """An image's explanation has the model sentence followed by its C2PA one (no SynthID)."""
    finding = ClassifierFinding(status="completed", estimate=0.7, threshold=0.6205)
    _, _, evidence, explanation = evaluate(
        finding,
        C2PAFinding(status="missing_credential"),
        SynthIDFinding(status="unavailable"),
        "image",
    )
    assert evidence == ["classifier"]
    assert explanation == (
        "The model estimate (70%) is at or above the AI cutoff (62%). "
        "No C2PA Content Credentials were found in this image."
    )


def test_prepared_image_is_a_square_jpeg_without_metadata():
    """normalize_image: 288 x 288 RGB JPEG, cropped from the center, with no EXIF."""
    source = io.BytesIO()
    exif = Image.Exif()
    exif[0x010F] = "Test Camera"  # Make
    Image.new("RGBA", (600, 400), (10, 200, 30, 255)).convert("RGB").save(source, "JPEG", exif=exif)
    prepared = normalize_image(source.getvalue())
    with Image.open(io.BytesIO(prepared)) as image:
        assert image.format == "JPEG"
        assert image.mode == "RGB"
        assert image.size == (288, 288)
        assert not image.getexif()


def test_prepared_image_applies_the_exif_rotation():
    """A photo stored sideways with an EXIF rotation tag is turned upright before cropping."""
    source = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90 degrees
    image = Image.new("RGB", (400, 300), (255, 255, 255))
    image.paste((0, 0, 0), (0, 0, 100, 300))  # black stripe, 100 px wide, on the left edge
    image.save(source, "JPEG", exif=exif)
    with Image.open(io.BytesIO(normalize_image(source.getvalue()))) as prepared:
        # Upright, the image is 300 x 400 with the stripe along the top; the centered square
        # crop drops the top 50 px, so the top rows are still dark and the bottom ones light.
        assert prepared.getpixel((144, 5))[0] < 100
        assert prepared.getpixel((144, 280))[0] > 200


def test_shorter_side():
    assert shorter_side(image_bytes(size=(500, 300))) == 300


def test_a_local_model_folder_is_used_without_downloading(tmp_path, monkeypatch):
    """resolve_model_dir uses an existing local folder and never calls Hugging Face."""

    def no_download(**_):
        raise AssertionError("should not download")

    monkeypatch.setattr(model_files, "snapshot_download", no_download)
    assert model_files.resolve_model_dir(tmp_path, "name/repo", "abc123", "model-v1") == tmp_path


def test_a_missing_local_folder_downloads_that_version(tmp_path, monkeypatch):
    """Without a local folder, the pinned revision of the version's folder is downloaded."""
    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        return str(tmp_path / "snapshot")

    monkeypatch.setattr(model_files, "snapshot_download", fake_download)
    folder = model_files.resolve_model_dir(tmp_path / "missing", "name/repo", "abc123", "model-v1")
    assert folder == tmp_path / "snapshot" / "model-v1"
    assert calls == [
        {"repo_id": "name/repo", "revision": "abc123", "allow_patterns": ["model-v1/*"]}
    ]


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
