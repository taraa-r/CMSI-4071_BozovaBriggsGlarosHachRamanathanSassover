"""Check that prepare_data.py removed the file shortcuts, before any training.

The Nov 9 check (explore_openfake.py) found real and AI images differ in format, JPEG
quality, file size, image size and camera data. This reruns that table on the PREPARED
images, then asks for each file property: could it alone tell real from AI? It reports the
ROC AUC, where 0.5 means no better than a coin flip and 1.0 means a perfect shortcut.
Any property outside 0.45-0.55 is flagged.

Run from the ml folder:
    .venv/bin/python image/check_shortcuts.py                       (checks train and validation)
    .venv/bin/python image/check_shortcuts.py --inspect-model tiny-random-sana
Options:
    --data-dir PATH         where prepare_data.py wrote its files (default ml/data/image)
    --inspect-model NAME    save a contact sheet of 16 raw OpenFake validation images from one
                            generator, to look at by eye (e.g. to check an excluded generator)

Also saves contact sheets of 16 prepared real and 16 prepared AI images to the data folder.
"""

import argparse
import io
import random
from pathlib import Path

import pandas as pd
from huggingface_hub import HfFileSystem
from openfake import describe_image, read_group, row_groups, split_files
from PIL import Image, ImageDraw

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "image"
PROPERTIES = {
    "bytes": "File size",
    "width": "Width",
    "height": "Height",
    "jpeg_quality": "JPEG quality",
}
FLAG_LOW, FLAG_HIGH = 0.45, 0.55
SEED = 42
REAL_LABEL, AI_LABEL = 0, 1
BYTES_PER_KB = 1024
SHEET_IMAGES = 16  # images per contact sheet
SHEET_COLUMNS = 4
TITLE_HEIGHT = 14  # pixels under each thumbnail for its title
TITLE_CHARS = 26
PROMPT_PREVIEW_CHARS = 60


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace with data_dir and inspect_model.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--inspect-model", default=None)
    return parser.parse_args()


def auc(values: pd.Series, labels: pd.Series) -> float:
    """Measure how well one property alone tells AI (1) from real (0): ROC AUC via average ranks.

    Args:
        values: The property for each image.
        labels: Each image's label.

    Returns:
        The AUC: 0.5 = coin flip, 1.0 (or 0.0) = perfect shortcut.

    Raises:
        ZeroDivisionError: If either label is missing.
    """
    ranks = values.rank()
    n_ai, n_real = int((labels == AI_LABEL).sum()), int((labels == REAL_LABEL).sum())
    return (ranks[labels == AI_LABEL].sum() - n_ai * (n_ai + 1) / 2) / (n_ai * n_real)


def contact_sheet(images: list[bytes], titles: list[str], path: Path, thumb: int = 160) -> None:
    """Save up to 16 images as a 4 x 4 grid of thumbnails, each with a short title.

    Args:
        images: Image files' bytes.
        titles: One title per image.
        path: Where to save the PNG.
        thumb: Thumbnail side in pixels.

    Side effect: writes the PNG and prints its path.
    """
    rows = SHEET_IMAGES // SHEET_COLUMNS
    sheet = Image.new("RGB", (thumb * SHEET_COLUMNS, (thumb + TITLE_HEIGHT) * rows), "white")
    draw = ImageDraw.Draw(sheet)
    # Place each image in the grid, left to right, top to bottom.
    for index, (data, title) in enumerate(zip(images[:SHEET_IMAGES], titles[:SHEET_IMAGES])):
        with Image.open(io.BytesIO(data)) as image:
            image = image.convert("RGB")
            image.thumbnail((thumb, thumb))
            left = (index % SHEET_COLUMNS) * thumb
            top = (index // SHEET_COLUMNS) * (thumb + TITLE_HEIGHT)
            sheet.paste(image, (left, top))
            draw.text((left + 2, top + thumb), title[:TITLE_CHARS], fill="black")
    sheet.save(path)
    print(f"  Saved {path}")


def check_split(df: pd.DataFrame, split: str) -> list[str]:
    """Print the file-property table for one split and test each property as a shortcut.

    Args:
        df: The split's prepared images (image and label columns).
        split: "train" or "validation", for the messages.

    Returns:
        One message per property whose AUC is outside 0.45-0.55.

    Side effect: prints to stdout.
    """
    info = pd.DataFrame([describe_image(data) for data in df["image"]])
    info["label"] = df["label"].values
    real, ai = info[info.label == REAL_LABEL], info[info.label == AI_LABEL]
    print(f"\n=== {split}: {len(real):,} real | {len(ai):,} AI prepared images ===")
    print(f"{'':<26}{'real':>10}{'AI':>10}")
    # One table row per property: (label, function that summarizes a group of images).
    for name, summarize in [
        ("JPEG (share)", lambda group: f"{(group['format'] == 'JPEG').mean():.0%}"),
        ("Median width (px)", lambda group: f"{group['width'].median():.0f}"),
        ("Median file size (KB)", lambda group: f"{group['bytes'].median() / BYTES_PER_KB:.1f}"),
        ("Median JPEG quality", lambda group: f"{group['jpeg_quality'].median():.0f}"),
        ("Has camera data (EXIF)", lambda group: f"{group['has_exif'].mean():.0%}"),
        ("Square", lambda group: f"{(group['width'] == group['height']).mean():.0%}"),
        ("Within SRS image limits", lambda group: f"{group['within_srs_limits'].mean():.0%}"),
    ]:
        print(f"{name:<26}{summarize(real):>10}{summarize(ai):>10}")

    print(
        "\nCould this property alone tell real from AI? (AUC: 0.5 = coin flip, 1.0 = perfect shortcut)"
    )
    flagged = []
    # Test each file property on its own.
    for column, name in PROPERTIES.items():
        score = auc(info[column].astype(float), info["label"])
        is_shortcut = not FLAG_LOW <= score <= FLAG_HIGH
        print(f"  {name:<14} {score:.3f}  {'<- SHORTCUT LEFT' if is_shortcut else 'ok'}")
        # Remember it for the final summary.
        if is_shortcut:
            flagged.append(f"{split}: {name} AUC {score:.3f}")
    return flagged


def inspect_model(model: str, out_dir: Path) -> None:
    """Find 16 raw validation images from one generator and save them as a contact sheet.

    Args:
        model: The generator's name in OpenFake.
        out_dir: Where to save inspect_<model>.png.

    Side effect: reads OpenFake over the network, prints each image found, writes the PNG.
    """
    fs = HfFileSystem()
    images, titles = [], []
    groups = row_groups(fs, split_files(fs, "validation"), random.Random(SEED))
    next_group = next(groups, None)
    # Read row groups until there are enough images or the files run out.
    while next_group is not None:
        path, group = next_group
        labels = read_group(fs, path, group, ["model"])
        # Only download the images of groups that contain this generator.
        if any(row["model"] == model for row in labels):
            # Keep this generator's images from the group.
            for record in read_group(fs, path, group, ["image", "model", "prompt"]):
                # Other generators share the group; skip their images.
                if record["model"] == model:
                    data = record["image"]["bytes"]
                    info = describe_image(data)
                    print(
                        f"  {info.get('format')} {info.get('width')}x{info.get('height')} "
                        f"{len(data) / BYTES_PER_KB:.0f} KB  "
                        f"prompt: {(record['prompt'] or '')[:PROMPT_PREVIEW_CHARS]}"
                    )
                    images.append(data)
                    titles.append((record["prompt"] or "")[:TITLE_CHARS])
        next_group = next(groups, None) if len(images) < SHEET_IMAGES else None
    # The generator may not appear in validation at all.
    if not images:
        print(f"  No {model} images found in validation.")
        return
    contact_sheet(images, titles, out_dir / f"inspect_{model}.png")


def save_sample_sheets(df: pd.DataFrame, split: str, out_dir: Path) -> None:
    """Save contact sheets of up to 16 random real and 16 random AI images from one split.

    Args:
        df: The split's prepared images (image, label and model columns).
        split: "train" or "validation", for the file names.
        out_dir: Where to save sheet_<split>_real.png and sheet_<split>_ai.png.

    Side effect: writes two PNGs.
    """
    # One sheet per label.
    for label, word in [(REAL_LABEL, "real"), (AI_LABEL, "ai")]:
        sample = df[df.label == label].sample(
            n=min(SHEET_IMAGES, (df.label == label).sum()), random_state=SEED
        )
        contact_sheet(
            list(sample["image"]),
            list(sample["model"]),
            out_dir / f"sheet_{split}_{word}.png",
        )


def main():
    """Check the prepared splits for file shortcuts (or, with --inspect-model, inspect a generator).

    Side effect: prints the checks and writes contact sheets to the data folder.
    """
    args = parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    # --inspect-model is a separate job: do it and stop.
    if args.inspect_model:
        print(f"Looking for {args.inspect_model} images in OpenFake validation...")
        inspect_model(args.inspect_model, args.data_dir)
        return

    flagged = []
    # Check each split that has been prepared.
    for split in ("train", "validation"):
        files = sorted(args.data_dir.glob(f"{split}-*.parquet"))
        # Skip a split prepare_data.py hasn't written.
        if not files:
            print(f"\nNo {split} files in {args.data_dir}; run prepare_data.py first.")
        else:
            df = pd.concat(pd.read_parquet(path) for path in files).reset_index(drop=True)
            flagged += check_split(df, split)
            save_sample_sheets(df, split, args.data_dir)

    print(
        "\nResult: "
        + (
            "no file shortcuts found."
            if not flagged
            else "shortcuts left, decide before training:\n  " + "\n  ".join(flagged)
        )
    )


if __name__ == "__main__":
    main()
