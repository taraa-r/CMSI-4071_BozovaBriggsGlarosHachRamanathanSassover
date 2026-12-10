"""Shared OpenFake settings and readers, used by explore_openfake.py, prepare_data.py and
check_shortcuts.py. OpenFake is read straight from Hugging Face; it is never downloaded whole.
"""

import io
import random
import time

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from PIL import Image

REPO = "datasets/ComplexDataLab/OpenFake"
REVISION = "00b2f0ae3f5f7684c4b00f794f4c500076a9355d"  # pinned in DATASETS.md
LABELS = {"real": 0, "fake": 1}

# SRS 5.5.3 image limits
FORMATS = {"JPEG", "PNG", "WEBP"}
MIN_SIDE, MAX_SIDE = 32, 4096
MAX_PIXELS = 16_000_000
BYTES_PER_MIB = 1024 * 1024
MAX_BYTES = 10 * BYTES_PER_MIB
PIXELS_PER_MEGAPIXEL = 1e6
RETRY_WAIT_SECONDS = 30

# Standard JPEG luminance table at quality 50, used to estimate an image's JPEG quality.
# fmt: off
STANDARD_LUMA = [
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
]
# fmt: on

# libjpeg scales the standard table by a percentage: 5000 / quality below quality 50, and
# 200 - 2 * quality from 50 up (scale 100 at quality 50). estimate_jpeg_quality inverts this.
QUALITY_SCALE_HIGH_BASE = 200
QUALITY_SCALE_LOW_NUMERATOR = 5000
QUALITY_SCALE_AT_50 = 100
MIN_QUALITY, MAX_QUALITY = 1.0, 100.0


def split_files(fs: HfFileSystem, split: str) -> list[str]:
    """List one OpenFake split's parquet files at the pinned revision.

    Args:
        fs: A Hugging Face file system.
        split: The split's file prefix, e.g. "train" or "validation".

    Returns:
        The file paths, sorted.
    """
    return sorted(fs.glob(f"{REPO}@{REVISION}/core/{split}-*.parquet"))


def read_labels(fs: HfFileSystem, path: str):
    """Read one file's label columns (no images).

    Args:
        fs: A Hugging Face file system.
        path: The parquet file.

    Returns:
        A DataFrame with label, model, type and image_sha256.
    """
    with fs.open(path) as file:
        return (
            pq.ParquetFile(file)
            .read(columns=["label", "model", "type", "image_sha256"])
            .to_pandas()
        )


def row_groups(fs: HfFileSystem, files: list[str], rng: random.Random):
    """Yield (file, row group) pairs in random order, one group per file per pass.

    A row group is a chunk of about 70 images, mixed real and AI. Spreading picks across files
    keeps the sample varied. A file's footer is only opened when it is first needed.

    Args:
        fs: A Hugging Face file system.
        files: The parquet files to draw from.
        rng: A seeded random generator, so the order is the same every run.

    Yields:
        (path, row group index) pairs, until every group of every file has been given.
    """
    order = list(files)
    rng.shuffle(order)
    remaining = {}
    # Keep passing over the files until every one runs out of groups.
    while order:
        # One group from each file still in the running.
        for path in list(order):
            # First visit: open the footer and shuffle the file's group numbers.
            if path not in remaining:
                group_count = num_row_groups(fs, path)
                remaining[path] = rng.sample(range(group_count), group_count)
            # Give the next group, or drop the file once it has none left.
            if remaining[path]:
                yield path, remaining[path].pop()
            else:
                order.remove(path)


def num_row_groups(fs: HfFileSystem, path: str, attempts: int = 3) -> int:
    """Count the row groups in a file, retrying if it can't be opened.

    Args:
        fs: A Hugging Face file system.
        path: The parquet file.
        attempts: How many times to try before giving up.

    Returns:
        The number of row groups, or 0 (skip the file) if every attempt failed.

    Side effect: prints a message and waits 30 s after each failed attempt but the last.
    """
    group_count = None
    attempt = 0
    # Try until the file opens or the attempts run out.
    while group_count is None and attempt < attempts:
        try:
            with fs.open(path) as file:
                group_count = pq.ParquetFile(file).num_row_groups
        except Exception as error:  # e.g. the wifi dropped
            print(
                f"  Couldn't open {path.rsplit('/', 1)[-1]} ({type(error).__name__}), "
                + ("retrying in 30 s" if attempt + 1 < attempts else "skipping it")
            )
            # Wait before trying again, unless this was the last try.
            if attempt + 1 < attempts:
                time.sleep(RETRY_WAIT_SECONDS)
        attempt += 1
    return group_count if group_count is not None else 0


def read_group(fs: HfFileSystem, path: str, group: int, columns: list[str]) -> list[dict]:
    """Read some columns of one row group.

    Args:
        fs: A Hugging Face file system.
        path: The parquet file.
        group: The row group's index.
        columns: The columns to read.

    Returns:
        One dict per row.
    """
    with fs.open(path) as file:
        return pq.ParquetFile(file).read_row_group(group, columns=columns).to_pylist()


def normalize_type(value):
    """Give each generator type one spelling: Base -> base, Fine-tune -> finetune, LoRA -> lora.

    Args:
        value: The type as written in OpenFake (or a missing value).

    Returns:
        The lowercase spelling without "-" or spaces; non-strings are returned unchanged.
    """
    # Missing values (None, NaN) are left alone.
    if not isinstance(value, str):
        return value
    return value.lower().replace("-", "").replace(" ", "")


def jpeg_quality(image: Image.Image) -> float | None:
    """Estimate JPEG quality (1-100) from the image's luminance quantization table.

    Args:
        image: An open Pillow image.

    Returns:
        The rough quality, or None if the image has no luminance table.
    """
    tables = getattr(image, "quantization", None)
    # Not a JPEG, or no luminance table to compare.
    if not tables or 0 not in tables:
        return None
    # The image's table as a percentage of the standard one (order-independent).
    scale = sum(tables[0]) * QUALITY_SCALE_AT_50 / sum(STANDARD_LUMA)
    if scale <= QUALITY_SCALE_AT_50:
        quality = (QUALITY_SCALE_HIGH_BASE - scale) / 2
    else:
        quality = QUALITY_SCALE_LOW_NUMERATOR / scale
    return round(max(MIN_QUALITY, min(MAX_QUALITY, quality)))


def describe_image(data: bytes) -> dict:
    """Describe an image file: format, size, JPEG quality, EXIF, and whether SRS 5.5.3 allows it.

    Args:
        data: The image file's bytes.

    Returns:
        Dict with format, mode, width, height, jpeg_quality, has_exif, animated, bytes,
        megapixels and within_srs_limits; or only {"format": "unreadable: <error>"}.
    """
    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
            info = {
                "format": image.format,
                "mode": image.mode,
                "width": width,
                "height": height,
                "jpeg_quality": jpeg_quality(image) if image.format == "JPEG" else None,
                "has_exif": len(image.getexif()) > 0,
                "animated": getattr(image, "is_animated", False),
            }
    except Exception as error:
        return {"format": f"unreadable: {type(error).__name__}"}
    info["bytes"] = len(data)
    info["megapixels"] = width * height / PIXELS_PER_MEGAPIXEL
    info["within_srs_limits"] = (
        info["format"] in FORMATS
        and not info["animated"]
        and MIN_SIDE <= width <= MAX_SIDE
        and MIN_SIDE <= height <= MAX_SIDE
        and width * height <= MAX_PIXELS
        and len(data) <= MAX_BYTES
    )
    return info
