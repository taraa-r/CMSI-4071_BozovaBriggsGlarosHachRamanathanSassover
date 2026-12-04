"""Label each prepared image's style with CLIP, then match styles between real and AI (Nov 12).

Why: in OpenFake, AI images include many more illustrations, graphics and 3D renders than
real images do (full validation set: 44% of AI vs 24% of real are not photos). The first
model, trained with only illustrations capped (Nov 11), learned "doesn't look like a normal
photo = AI": it flagged real posters, CGI and glossy studio photos, and missed photorealistic
AI (ERROR_ANALYSIS.md). So now every style is matched in train: in each style group, real and
AI keep the same number of images. The model can no longer learn style as a shortcut and has
to find signs of AI within each style.

Validation is NOT matched: it keeps every image. Matching only matters where the model learns
(train). The false-positive rate (real images only) and recall (AI images only) don't need
styles balanced across the two groups, and the test set won't be matched either, so the cutoff
chosen on validation should face the same kind of images. Results are reported by style instead.

Style groups (CLIP's best-matching description; photos split by how sure CLIP is):
    photo (clear)   style "photo" and p_photo >= 0.8
    photo (unclear) style "photo" and p_photo < 0.8: polished, staged or edited-looking photos
    illustration, render, graphic
The groups don't need to be exactly right: the classifier only sees CLIP features, so
balancing what CLIP perceives is what removes the shortcut.

Run after prepare_data.py, from the ml folder:
    python image/label_styles.py [--data-dir PATH] [--rescore]
The first run scores every image with CLIP (a GPU makes it quick). Later runs reuse the scores
in styles.parquet and only redo the matching (seconds, CPU is fine); --rescore forces CLIP again.
After this, rerun extract_features.py: it builds features only for the kept images.

Writes styles.parquet next to the data: one row per image (row_id, split, label, model,
style scores, style, style_group, keep). Training and evaluation use only rows with
keep == True; the style columns let errors be checked by style after training.
"""

import argparse
import io
import json
import random
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

CLIP_MODEL = "openai/clip-vit-base-patch16"
CLIP_REVISION = "57c216476eefef5ab752ec549e440a49ae4ae5f3"  # pinned in DATASETS.md
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "image"
SEED = 42
BATCH = 64
REAL_LABEL, AI_LABEL = 0, 1
LOGIT_SCALE = 100  # CLIP's usual scale on image-text similarity before softmax

# CLIP compares each image with these descriptions; the best match is the image's style.
STYLES = {
    "photo": "a photo",
    "illustration": "a drawing, painting, cartoon, anime or digital illustration",
    "render": "a 3D render or video game graphics",
    "graphic": "a poster, advertisement or graphic design with text",
}
MIN_ILLUSTRATION_SCORE = 0.5  # is_illustration column (the Nov 11 cap); kept for reference
CLEAR_PHOTO_SCORE = 0.8  # photos below this go in the "photo (unclear)" group
MATCHED_SPLITS = ("train",)  # validation keeps every image (see the docstring)


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace with data_dir and rescore.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--rescore", action="store_true", help="run CLIP again even if styles.parquet has scores"
    )
    return parser.parse_args()


def style_scores(images: list[bytes], model, processor, device) -> pd.DataFrame:
    """Score how well each image matches each STYLES description, using CLIP.

    Args:
        images: Image files' bytes.
        model: The loaded CLIPModel.
        processor: Its CLIPProcessor.
        device: "cuda" or "cpu".

    Returns:
        One row per image with a p_<style> column per style (each row sums to 1).

    Side effect: prints progress.
    """
    with torch.no_grad():
        text = processor(text=list(STYLES.values()), return_tensors="pt", padding=True).to(device)
        text_features = model.get_text_features(**text)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        scores = []
        # Score the images in batches.
        for start in range(0, len(images), BATCH):
            batch = [
                Image.open(io.BytesIO(data)).convert("RGB")
                for data in images[start : start + BATCH]
            ]
            pixels = processor(images=batch, return_tensors="pt").to(device)
            features = model.get_image_features(**pixels)
            features = features / features.norm(dim=-1, keepdim=True)
            scores.append((LOGIT_SCALE * features @ text_features.T).softmax(dim=-1).cpu())
            print(f"\r  {min(start + BATCH, len(images)):,} / {len(images):,} images", end="")
    print()
    return pd.DataFrame(torch.cat(scores).numpy(), columns=[f"p_{name}" for name in STYLES])


def style_group(df: pd.DataFrame) -> pd.Series:
    """Put each image in a style group, splitting photos by how sure CLIP is.

    Args:
        df: Rows with style and p_photo columns.

    Returns:
        "photo (clear)", "photo (unclear)", or the style itself, per row.
    """
    clear = (df["style"] == "photo") & (df["p_photo"] >= CLEAR_PHOTO_SCORE)
    group = df["style"].where(df["style"] != "photo", "photo (unclear)")
    return group.where(~clear, "photo (clear)")


def match_styles(df: pd.DataFrame, rng: random.Random) -> pd.Series:
    """Decide which images to keep: in every style group, the same number of real and AI.

    The larger side is trimmed at random, so the kept set stays balanced (real = AI) and no
    style is more common on one side. Images are sorted by row_id first so reruns match.

    Args:
        df: Rows with style_group, label and row_id columns.
        rng: A seeded random generator.

    Returns:
        A boolean array over df's rows: True = keep.
    """
    keep = set()
    # Trim each style group separately.
    for _, rows in df.groupby("style_group"):
        real = sorted(
            rows.index[rows["label"] == REAL_LABEL], key=lambda index: df.at[index, "row_id"]
        )
        ai = sorted(rows.index[rows["label"] == AI_LABEL], key=lambda index: df.at[index, "row_id"])
        count = min(len(real), len(ai))
        keep |= set(rng.sample(real, count)) | set(rng.sample(ai, count))
    return df.index.isin(keep)


def style_table(df: pd.DataFrame) -> str:
    """Format a table of image counts per style group, with each group's share of real / AI.

    Args:
        df: Rows with style_group and label columns.

    Returns:
        The table as text.
    """
    counts = pd.crosstab(df["style_group"], df["label"].map({REAL_LABEL: "real", AI_LABEL: "AI"}))
    shares = (counts / counts.sum() * 100).round(0).astype(int).astype(str).add("%")
    return counts.astype(str).add(" (").add(shares).add(")").to_string()


def scored_split(split: str, args, saved: pd.DataFrame | None, clip: list) -> pd.DataFrame | None:
    """Load one split's images with style scores, reusing those in styles.parquet when possible.

    Args:
        split: "train" or "validation".
        args: The command-line options (for data_dir).
        saved: The existing styles.parquet, or None to run CLIP.
        clip: [model, processor, device], or an empty list; filled in (loading CLIP)
            the first time CLIP is needed, so a later split can reuse it.

    Returns:
        The split's rows with p_<style> columns, or None if the split hasn't been prepared.

    Side effect: prints progress; may load CLIP into clip.
    """
    files = sorted(args.data_dir.glob(f"{split}-*.parquet"))
    # Nothing to label for this split yet.
    if not files:
        print(f"No {split} files in {args.data_dir}; run prepare_data.py first.")
        return None
    df = pd.concat(
        pd.read_parquet(path, columns=["row_id", "label", "model", "type", "image_sha256"])
        for path in files
    ).reset_index(drop=True)
    print(f"\n=== {split}: {len(df):,} images ===")
    score_cols = [f"p_{name}" for name in STYLES]
    # Saved scores exist: reuse them if they cover every image of this split.
    if saved is not None:
        old = saved[saved["split"] == split].drop_duplicates("row_id").set_index("row_id")
        # Same images as when the scores were saved.
        if set(df["row_id"]) <= set(old.index):
            print(
                "  Reusing the CLIP style scores in styles.parquet (--rescore to run CLIP again)."
            )
            return df.join(old[score_cols], on="row_id")
        print("  styles.parquet doesn't cover these images (the data was rebuilt); running CLIP.")
    # Load CLIP once, for the first split that needs it.
    if not clip:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  Loading CLIP on {device}...")
        clip += [
            CLIPModel.from_pretrained(CLIP_MODEL, revision=CLIP_REVISION).to(device).eval(),
            CLIPProcessor.from_pretrained(CLIP_MODEL, revision=CLIP_REVISION),
            device,
        ]
    images = pd.concat(pd.read_parquet(path, columns=["image"]) for path in files)["image"].tolist()
    return pd.concat([df, style_scores(images, *clip)], axis=1)


def label_split(df: pd.DataFrame, split: str) -> dict:
    """Add the style columns and keep flags to one split, and print what was kept.

    Args:
        df: The split's images with style scores (from scored_split()); changed in place.
        split: "train" or "validation". Splits in MATCHED_SPLITS are style-matched.

    Returns:
        The split's manifest note: group counts before matching and the kept counts.

    Side effect: adds style, is_illustration, style_group, split and keep columns to df,
    and prints the style tables.
    """
    df["style"] = df[[f"p_{name}" for name in STYLES]].idxmax(axis=1).str.removeprefix("p_")
    df["is_illustration"] = (df["style"] == "illustration") & (
        df["p_illustration"] >= MIN_ILLUSTRATION_SCORE
    )
    df["style_group"] = style_group(df)
    df["split"] = split
    print("Style groups (count and share within real / AI):\n" + style_table(df))
    # Train is matched by style; validation keeps every image.
    if split in MATCHED_SPLITS:
        df["keep"] = match_styles(df, random.Random(f"{SEED}-{split}"))
        print("After matching:\n" + style_table(df[df["keep"]]))
    else:
        df["keep"] = True
        print(
            "Not matched: all images kept, so validation looks like the test set (results are reported by style)."
        )

    kept = df[df["keep"]]
    print(
        f"Kept {(kept.label == REAL_LABEL).sum():,} real + {(kept.label == AI_LABEL).sum():,} AI "
        f"(dropped {(~df['keep']).sum():,} of {len(df):,}, {(~df['keep']).mean():.0%})"
    )
    return {
        "groups_before": {
            f"{group} {'real' if label == REAL_LABEL else 'ai'}": int(count)
            for (group, label), count in df.groupby(["style_group", "label"]).size().items()
        },
        "kept_real": int((kept.label == REAL_LABEL).sum()),
        "kept_ai": int((kept.label == AI_LABEL).sum()),
    }


def save_results(args, styles_path: Path, results: list, manifest_note: dict) -> None:
    """Write styles.parquet and record the matching settings in manifest.json.

    Args:
        args: The command-line options (for data_dir).
        styles_path: Where styles.parquet goes.
        results: The labeled splits.
        manifest_note: Per-split notes from label_split().

    Side effect: writes styles.parquet and manifest.json.
    """
    pd.concat(results, ignore_index=True).to_parquet(styles_path, index=False)
    manifest_path = args.data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.pop("style_cap", None)  # the Nov 11 illustration-only cap, replaced by matching
    manifest["style_matching"] = {
        "clip_model": CLIP_MODEL,
        "clip_revision": CLIP_REVISION,
        "styles": STYLES,
        "clear_photo_score": CLEAR_PHOTO_SCORE,
        **manifest_note,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nSaved {styles_path}. Next: extract_features.py (features for the kept images).")


def main():
    """Score (or reuse scores for) each split's styles, match train by style, and save.

    Side effect: may run CLIP; writes styles.parquet and updates manifest.json.
    """
    args = parse_args()
    styles_path = args.data_dir / "styles.parquet"
    saved = None
    # Reuse saved scores unless --rescore was given.
    if styles_path.exists() and not args.rescore:
        saved = pd.read_parquet(styles_path)
        # An old styles.parquet without every score column can't be reused.
        if not {f"p_{name}" for name in STYLES} <= set(saved.columns):
            saved = None

    # clip starts empty; scored_split() loads CLIP into it the first time it is needed.
    results, manifest_note, clip = [], {}, []
    # Label each split that has been prepared.
    for split in ("train", "validation"):
        df = scored_split(split, args, saved, clip)
        # Skip a split prepare_data.py hasn't written.
        if df is not None:
            manifest_note[split] = label_split(df, split)
            results.append(df)

    # Nothing to save if no split was found.
    if results:
        save_results(args, styles_path, results, manifest_note)


if __name__ == "__main__":
    main()
