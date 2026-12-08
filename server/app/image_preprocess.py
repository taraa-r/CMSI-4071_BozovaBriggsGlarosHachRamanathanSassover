"""Prepare an image for the image model exactly as validation and testing did.

This is the server copy of ml/image/preprocess.normalize_image with its fixed (no rng) settings.
The model learned on, and was calibrated and tested on, images prepared this way, so its scores
and cutoff only hold for prepared images. Re-saving every image as the same kind of JPEG also
keeps the model from judging by file format instead of the picture (ml/image/DATASETS.md).

Only the model sees the prepared copy; C2PA and SynthID check the original bytes.
"""

import io

from PIL import Image, ImageOps

# ml/image/preprocess.py SETTINGS["fixed"]. Keep these the same as there.
CROP_FRACTION = 1.0  # centered square crop, as a share of the shorter side
SIZE = 288  # output side in pixels
JPEG_QUALITY = 90


def normalize_image(data: bytes) -> bytes:
    """Return the image as a square, metadata-free RGB JPEG for the model.

    Steps: apply the EXIF rotation, convert to RGB, crop a centered square from the full shorter
    side, resize it to 288 x 288 (LANCZOS), and save it as a JPEG at quality 90 with no metadata.

    Args:
        data: The original image file's bytes.

    Returns:
        The prepared JPEG's bytes.

    Raises:
        PIL.UnidentifiedImageError: If data is not an image Pillow can read.
    """
    with Image.open(io.BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")  # applies rotation, drops alpha

    width, height = image.size
    side = round(min(width, height) * CROP_FRACTION)
    left, top = (width - side) // 2, (height - side) // 2

    image = image.crop((left, top, left + side, top + side))
    image = image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=JPEG_QUALITY)  # no exif/icc passed, so none is written
    return out.getvalue()


def shorter_side(data: bytes) -> int:
    """Return the image's shorter side in pixels (rotation does not change it).

    Args:
        data: The original image file's bytes (already validated).

    Returns:
        The smaller of its width and height.
    """
    with Image.open(io.BytesIO(data)) as image:
        return min(image.size)
