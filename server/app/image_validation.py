"""Validate submitted images before running detection models (SRS 5.5.3)."""

import base64
import binascii
import io

from PIL import Image, UnidentifiedImageError

BYTES_PER_MIB = 1024 * 1024
PIXELS_PER_MILLION = 1_000_000

# Image limits from SRS 5.5.3.
MAX_IMAGE_BYTES = 10 * BYTES_PER_MIB
MIN_SIDE = 32
MAX_SIDE = 4096
MAX_PIXELS = 16_000_000

# Base64 turns every 3 bytes into 4 characters.
BASE64_BYTES_PER_GROUP = 3
BASE64_CHARS_PER_GROUP = 4
MAX_BASE64_CHARS = (
    (MAX_IMAGE_BYTES + BASE64_BYTES_PER_GROUP - 1) // BASE64_BYTES_PER_GROUP
) * BASE64_CHARS_PER_GROUP

ALLOWED_FORMATS = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}

TOO_LARGE_REASON = f"Image exceeds the {MAX_IMAGE_BYTES // BYTES_PER_MIB} MiB limit."


def validate_image(image_base64: str, mime_type: str):
    """Decode a submitted image and check it against the image limits.

    Args:
        image_base64: The image file, base64-encoded.
        mime_type: The MIME type the extension reported, such as "image/png".

    Returns:
        (image_bytes, None) if the image is valid, otherwise (None, reason) with a sentence
        saying why it was rejected.
    """
    # Check the approximate decoded size before decoding.
    encoded = image_base64.strip()

    if len(encoded) > MAX_BASE64_CHARS:
        return None, TOO_LARGE_REASON

    try:
        image_bytes = base64.b64decode(
            encoded,
            validate=True,
        )
    except (binascii.Error, ValueError):
        return None, "Invalid base64 image data."

    if len(image_bytes) > MAX_IMAGE_BYTES:
        return None, TOO_LARGE_REASON

    # Open the image and check its format and size; any decoding failure means bad data.
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            reason = check_image(image, mime_type)

            # Verify that a valid image can actually be decoded.
            if reason is None:
                image.load()

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ):
        return None, "Invalid or corrupted image data."

    if reason is not None:
        return None, reason

    return image_bytes, None


def check_image(image: Image.Image, mime_type: str) -> str | None:
    """Check an opened image's format, MIME type, dimensions, pixel count and animation.

    Args:
        image: The opened image (its pixels need not be loaded yet).
        mime_type: The MIME type the extension reported.

    Returns:
        None if the image is within the limits, otherwise the reason it is not.
    """
    actual_format = image.format
    width, height = image.size

    # Checks in order; the first one that fails gives the reason.
    if actual_format not in ALLOWED_FORMATS:
        return "Unsupported image format."

    if ALLOWED_FORMATS[actual_format] != mime_type:
        return "Image MIME type does not match its content."

    if not (MIN_SIDE <= width <= MAX_SIDE and MIN_SIDE <= height <= MAX_SIDE):
        return f"Image dimensions must be between {MIN_SIDE} and {MAX_SIDE} pixels per side."

    if width * height > MAX_PIXELS:
        return f"Image exceeds the {MAX_PIXELS // PIXELS_PER_MILLION} million pixel limit."

    # Only still WebP images are supported.
    if actual_format == "WEBP" and (
        getattr(image, "is_animated", False) or (getattr(image, "n_frames", 1) > 1)
    ):
        return "Animated WebP is not supported."

    return None
