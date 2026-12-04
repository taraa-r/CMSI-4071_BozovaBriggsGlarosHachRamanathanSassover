"""Look at OpenFake before training: real vs AI counts, generators, and shortcut checks.

OpenFake is ~3.4 TB, so this never downloads it whole. It reads directly from Hugging Face:
  1. Labels: only the small label/model/type columns (a few MB per file).
  2. Images: a few chunks of ~78 images (~90 MB each) from randomly chosen files.

Shortcut check: if real and AI images differ in file format, size, JPEG quality, or camera data
(EXIF), a model can learn that difference instead of real signs of AI. Anything that differs
must be evened out in data prep (see DATASETS.md).

Run from the ml folder:
    .venv\\Scripts\\python image\\explore_openfake.py                    (Windows)
    .venv/bin/python image/explore_openfake.py                         (Mac)
Options:
    --split validation|test|train   default validation (72 GB on Hugging Face; train is 3.3 TB)
    --label-files N    read labels from N random files of the split (default: all files)
    --image-files N    take images from N random files (default 8)
    --chunks-per-file N   chunks of ~78 images to download per file (default 1, ~90 MB each)

Saves one row per sampled image to ml/data/image/explore_<split>.csv.
"""

import argparse
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from openfake import LABELS, describe_image, read_labels, split_files
from PIL import Image

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "image"
REAL_LABEL, AI_LABEL = 0, 1
BYTES_PER_KB = 1024
MB_PER_CHUNK = 90  # rough download size of one row group
LABEL_READ_WORKERS = 8
IMAGE_READ_WORKERS = 4
TOP_GENERATORS = 25

Image.MAX_IMAGE_PIXELS = None  # we measure oversized images instead of refusing them


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace with split, label_files, image_files, chunks_per_file and seed.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    parser.add_argument("--label-files", type=int, default=None)
    parser.add_argument("--image-files", type=int, default=8)
    parser.add_argument("--chunks-per-file", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def sample_images(fs: HfFileSystem, path: str, chunks: int, rng: random.Random) -> list[dict]:
    """Download a few random row groups of one file and describe every image in them.

    Args:
        fs: A Hugging Face file system.
        path: The parquet file.
        chunks: How many row groups to read (fewer if the file has fewer).
        rng: A seeded random generator that picks the groups.

    Returns:
        One dict per image: label, model, type and describe_image()'s fields.
    """
    rows = []
    with fs.open(path) as file:
        parquet = pq.ParquetFile(file)
        group_count = parquet.num_row_groups
        # Read each chosen row group.
        for group in rng.sample(range(group_count), min(chunks, group_count)):
            table = parquet.read_row_group(group, columns=["image", "label", "model", "type"])
            # Describe each image in the group.
            for record in table.to_pylist():
                rows.append(
                    {
                        "label": LABELS[record["label"]],
                        "model": record["model"],
                        "type": record["type"],
                        **describe_image(record["image"]["bytes"]),
                    }
                )
    return rows


def pct(series: pd.Series) -> str:
    """Format the share of True values as a whole percentage.

    Args:
        series: Booleans.

    Returns:
        For example "42%".
    """
    return f"{series.mean():.0%}"


def report_labels(fs: HfFileSystem, files: list[str], args, rng: random.Random) -> None:
    """Section 1: read the label columns and print counts by label, source and generator.

    Args:
        fs: A Hugging Face file system.
        files: The split's parquet files.
        args: The command-line options (label_files).
        rng: The run's random generator (used only when --label-files samples files).

    Side effect: reads OpenFake over the network and prints to stdout.
    """
    label_files = (
        files if args.label_files is None else rng.sample(files, min(args.label_files, len(files)))
    )
    print(f"\nReading labels from {len(label_files)} file(s)...")
    with ThreadPoolExecutor(max_workers=LABEL_READ_WORKERS) as pool:
        meta = pd.concat(
            pool.map(lambda path: read_labels(fs, path), label_files), ignore_index=True
        )
    meta["label"] = meta["label"].map(LABELS)

    print(f"\n=== 1. Labels ({'all' if args.label_files is None else 'sampled'} files) ===")
    print(f"Images:            {len(meta):>9,}")
    real_rows, ai_rows = meta.label == REAL_LABEL, meta.label == AI_LABEL
    print(f"  real (0):        {real_rows.sum():>9,}  ({real_rows.mean():.0%})")
    print(f"  AI (1):          {ai_rows.sum():>9,}  ({ai_rows.mean():.0%})")
    print(f"Duplicate images (same SHA-256): {meta['image_sha256'].duplicated().sum():,}")
    print("\nReal images by source:")
    print(meta[real_rows]["model"].value_counts().to_string())
    fake = meta[ai_rows]
    print(f"\nAI images: {fake['model'].nunique()} generators. By type:")
    print(fake["type"].value_counts().to_string())
    print("\nMost common generators:")
    print(fake["model"].value_counts().head(TOP_GENERATORS).to_string())


def download_sample(fs: HfFileSystem, files: list[str], args, rng: random.Random) -> pd.DataFrame:
    """Section 2, part 1: download a sample of images from random files and describe them.

    Args:
        fs: A Hugging Face file system.
        files: The split's parquet files.
        args: The command-line options (image_files, chunks_per_file, seed).
        rng: The run's random generator, which picks the files.

    Returns:
        One row per sampled image (see sample_images()).

    Side effect: reads OpenFake over the network and prints the download size.
    """
    image_files = rng.sample(files, min(args.image_files, len(files)))
    print(
        f"\nDownloading {args.chunks_per_file} chunk(s) of images from each of {len(image_files)} file(s) "
        f"(~{MB_PER_CHUNK * args.chunks_per_file * len(image_files)} MB)..."
    )
    with ThreadPoolExecutor(max_workers=IMAGE_READ_WORKERS) as pool:
        sampled = pool.map(
            lambda path: sample_images(
                fs, path, args.chunks_per_file, random.Random(f"{args.seed}{path}")
            ),
            image_files,
        )
        images = pd.DataFrame([row for rows in sampled for row in rows])
    # Unreadable images have no value here; count them as False.
    for column in ("has_exif", "within_srs_limits"):
        images[column] = images[column].fillna(False).astype(bool)
    return images


def report_shortcuts(images: pd.DataFrame) -> None:
    """Section 2, part 2: print how real and AI images differ in file properties.

    Args:
        images: The sampled images (from download_sample()).

    Side effect: prints to stdout.
    """
    real, ai = images[images.label == REAL_LABEL], images[images.label == AI_LABEL]
    print(
        f"\n=== 2. Shortcut check: {len(images):,} sampled images "
        f"(real {len(real):,} | AI {len(ai):,}) ==="
    )
    print("\nFile format (share within each group):")
    formats = pd.crosstab(
        images["format"],
        images["label"].map({REAL_LABEL: "real", AI_LABEL: "AI"}),
        normalize="columns",
    )
    print((formats * 100).round(0).astype(int).astype(str).add("%").to_string())

    print(f"\n{'':<28}{'real':>12}{'AI':>12}")
    # One row per size property: the median of each group.
    for name, column in [
        ("Median width (px)", "width"),
        ("Median height (px)", "height"),
        ("Median megapixels", "megapixels"),
        ("Median file size (KB)", "bytes"),
    ]:
        real_median, ai_median = real[column].median(), ai[column].median()
        # File size is shown in KB.
        if column == "bytes":
            real_median, ai_median = real_median / BYTES_PER_KB, ai_median / BYTES_PER_KB
        print(f"{name:<28}{real_median:>12,.1f}{ai_median:>12,.1f}")
    jpeg = images[images["format"] == "JPEG"]
    # JPEG quality, for the JPEGs of each group.
    for label, word in [(REAL_LABEL, "real"), (AI_LABEL, "AI")]:
        quality = jpeg[jpeg.label == label]["jpeg_quality"]
        print(
            f"JPEG quality, {word:<5} (n={len(quality):>4}): "
            + (
                f"median {quality.median():.0f}, "
                f"middle half {quality.quantile(0.25):.0f}-{quality.quantile(0.75):.0f}"
                if len(quality)
                else "-"
            )
        )
    print(f"{'Has camera data (EXIF)':<28}{pct(real['has_exif']):>12}{pct(ai['has_exif']):>12}")
    print(
        f"{'Within SRS image limits':<28}{pct(real['within_srs_limits']):>12}"
        f"{pct(ai['within_srs_limits']):>12}"
    )
    print("\nAny big real-vs-AI gap above is a shortcut to remove in data prep.")


def main():
    """Report OpenFake's labels and a sampled shortcut check, and save the sample.

    Side effect: reads OpenFake over the network, prints a report and writes
    explore_<split>.csv to the data folder.
    """
    args = parse_args()
    rng = random.Random(args.seed)
    fs = HfFileSystem()
    files = split_files(fs, args.split)
    print(f"OpenFake core/{args.split}: {len(files)} files")

    # 1. Labels and generators
    report_labels(fs, files, args, rng)

    # 2. Shortcut check on a sample of images
    images = download_sample(fs, files, args, rng)
    report_shortcuts(images)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"explore_{args.split}.csv"
    images.to_csv(out, index=False)
    print(f"\nSaved per-image details to {out}")


if __name__ == "__main__":
    main()
