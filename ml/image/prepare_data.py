"""Build the balanced, shortcut-free image datasets used for training and validation.

Run from the ml folder:
    .venv\\Scripts\\python image\\prepare_data.py      (Windows)
    .venv/bin/python image/prepare_data.py             (Mac)

Options:
    --train-per-class N        up to N real AND N AI images in train (default 20,000)
    --validation-per-class N   the same for validation (default 2,500)
    --test-per-class N         the same for test (default 2,500)
    --test-min-side N          test only: skip images whose shorter side is under N px (default 288,
                               the size every image is resized to, so nothing is enlarged)
    --splits train validation  which splits to build (default both, train first). The test split is
                               built only when asked for by name (--splits test), at the very end.
    --out-dir PATH             where to write (default ml/data/image; on Colab, a Drive folder)
    --workers N                row groups downloaded at once (default 8; use 2 on home wifi)
    --redo                     rebuild a split even if it is already done with these settings

If a run is cut off (e.g. Colab disconnects), run the same command again: finished splits are
skipped and an unfinished one continues from its last saved batch (<out-dir>/partial-<split>/).

Quick test on a laptop (downloads about 1 GB):
    .venv/bin/python image/prepare_data.py --train-per-class 200 --validation-per-class 100 --workers 2

How it works:
  1. Reads random row groups (chunks of ~70 mixed real and AI images) from OpenFake core,
     at the pinned revision, until it has 30% more images per class than needed.
  2. Skips duplicates (same image_sha256), the excluded generators below, and images whose
     shorter side is under 400 px (in both groups, so no image is ever upscaled). For test the
     limit is 288 px instead (--test-min-side), see below.
  3. Runs every image through preprocess.normalize_image: random crop, size and JPEG quality
     for train, fixed values for validation (see preprocess.py for why).
  4. Balances: the same number of real and AI images, and within each group every generator
     (or real source, LAION / Pexels) gets an equal share, up to what is available.
     Validation images that also appear in train are dropped; test images that also appear in
     train or validation are dropped.

The test split is the final exam. It is only read when asked for by name (--splits test), after
the model, calibration and cutoff are final. It is prepared exactly like validation (same filters,
fixed preprocessing, same balancing), so the two are comparable, with one difference: the minimum
size. The 400 px rule exists so random training crops are never enlarged; the server applies no such
rule, and many ImageNet photos (often about 500 x 375) would be dropped. Test therefore keeps every
image at least 288 px on its shorter side, the size the fixed preprocessing resizes to, so nothing
is enlarged and the test looks more like what the extension will see. Its AI images come only from
generators never used in train or validation, and its real images from DOCCI and ImageNet.

Writes to the output folder (not stored in git; the seed makes it identical for everyone):
    train-00000.parquet ...       columns: image (JPEG bytes), label (0 real, 1 AI), model,
    validation-00000.parquet ...  type, row_id, image_sha256 (of the original file)
    test-00000.parquet ...        (only with --splits test)
    manifest.json                 counts, skips, seed and settings (SRS 5.3.4.11)
"""

import argparse
import io
import json
import math
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from itertools import islice
from pathlib import Path

import pandas as pd
from huggingface_hub import HfFileSystem
from openfake import LABELS, REVISION, normalize_type, read_group, row_groups, split_files
from PIL import Image
from preprocess import MIN_SOURCE_SIDE, SETTINGS, normalize_image

TEST_MIN_SIDE = SETTINGS["fixed"]["size"]  # 288: the fixed preprocessing never enlarges these

SEED = 42
DEFAULT_PER_CLASS = {"train": 20_000, "validation": 2_500, "test": 2_500}
SPLITS = ("train", "validation")  # built by default
ALL_SPLITS = SPLITS + ("test",)  # test only when named: it is used once, at the very end
MARGIN = 1.3  # collect 30% extra so balancing can trim the most common generators
BATCH_GROUPS = 16  # row groups per round, between progress updates
SHARD_ROWS = 2_000
COLUMNS = ["image", "label", "model", "type", "row_id", "image_sha256"]
REAL_LABEL, AI_LABEL = 0, 1
BYTES_PER_GB = 2**30
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "image"

# tiny-random-sana is a tiny, randomly initialized test model: its images are noise, not
# realistic AI images (checked Nov 10 with check_shortcuts.py --inspect-model).
EXCLUDED_MODELS = {"tiny-random-sana"}


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace with train/validation/test_per_class, test_min_side, splits,
        out_dir, workers and redo.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-per-class", type=int, default=DEFAULT_PER_CLASS["train"])
    parser.add_argument("--validation-per-class", type=int, default=DEFAULT_PER_CLASS["validation"])
    parser.add_argument("--test-per-class", type=int, default=DEFAULT_PER_CLASS["test"])
    parser.add_argument(
        "--test-min-side",
        type=int,
        default=TEST_MIN_SIDE,
        help=f"test only: smallest shorter side in px (default {TEST_MIN_SIDE}; train and "
        f"validation always use {MIN_SOURCE_SIDE})",
    )
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=ALL_SPLITS)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--redo", action="store_true", help="rebuild splits that are already done")
    return parser.parse_args()


def water_fill(counts: dict, target: int) -> dict:
    """Split target across buckets as evenly as possible, never more than a bucket has.

    E.g. counts {a: 500, b: 40, c: 300}, target 400 -> {a: 180, b: 40, c: 180}.

    Args:
        counts: How many items each bucket has.
        target: How many to take in total.

    Returns:
        How many to take from each bucket (all of them if the buckets hold no more than target).
    """
    # Enough room for everything: take it all.
    if sum(counts.values()) <= target:
        return dict(counts)
    low, high = 0, max(counts.values())
    # Binary search for the largest equal cap that still fits in target.
    while low < high:
        mid = (low + high + 1) // 2
        # The cap fits: try higher. Otherwise try lower.
        if sum(min(count, mid) for count in counts.values()) <= target:
            low = mid
        else:
            high = mid - 1
    quota = {bucket: min(count, low) for bucket, count in counts.items()}
    leftover = target - sum(quota.values())
    # Hand out what's left, one each, to the buckets that had more than the cap.
    for bucket in sorted(name for name, count in counts.items() if count > low)[:leftover]:
        quota[bucket] += 1
    return quota


def prepare_record(record: dict, split: str, min_side: int) -> tuple[dict | None, str | None]:
    """Prepare one downloaded image, or say why it was skipped.

    Args:
        record: One OpenFake row (image, label, model, type, row_id, image_sha256).
        split: "train" gets random preprocessing; other splits get the fixed one.
        min_side: The smallest allowed shorter side, in pixels.

    Returns:
        (row, None) for a usable image, or (None, reason) where reason is
        "excluded_model", "too_small" or "unreadable".
    """
    data = record["image"]["bytes"]
    # Test models that make noise, not realistic images.
    if record["model"] in EXCLUDED_MODELS:
        return None, "excluded_model"
    try:
        with Image.open(io.BytesIO(data)) as image:
            is_too_small = min(image.size) < min_side
        # Too small: random crops would have to be enlarged.
        if is_too_small:
            return None, "too_small"
        # Seeded per image, so results don't depend on download order.
        rng = random.Random(f"{SEED}-{record['image_sha256']}") if split == "train" else None
        prepared = normalize_image(data, rng)
    except Exception:
        return None, "unreadable"
    row = {
        "image": prepared,
        "label": LABELS[record["label"]],
        "model": record["model"],
        "type": normalize_type(record["type"]),
        "row_id": record["row_id"],
        "image_sha256": record["image_sha256"],
    }
    return row, None


def process_group(
    fs: HfFileSystem, path: str, group: int, split: str, min_side: int = MIN_SOURCE_SIDE
) -> tuple[list[dict], dict]:
    """Download one row group and prepare its usable images.

    Args:
        fs: A Hugging Face file system.
        path: The parquet file.
        group: The row group's index.
        split: The split being built (see prepare_record()).
        min_side: The smallest allowed shorter side, in pixels.

    Returns:
        (rows, stats): the prepared rows, and counts of skipped images by reason,
        failed_groups (1 if the download failed) and bytes downloaded.

    Side effect: prints a message if the download fails.
    """
    rows, skipped = [], {"excluded_model": 0, "too_small": 0, "unreadable": 0, "failed_groups": 0}
    downloaded = 0
    try:
        records = read_group(fs, path, group, COLUMNS)
    except Exception as error:  # still failing after huggingface_hub's own retries
        print(f"  Skipped a row group that failed to download ({type(error).__name__})")
        return [], {**skipped, "failed_groups": 1, "bytes": 0}
    # Prepare each image, counting the ones skipped.
    for record in records:
        downloaded += len(record["image"]["bytes"])
        row, skip_reason = prepare_record(record, split, min_side)
        # Keep usable images; count the rest by reason.
        if row is None:
            skipped[skip_reason] += 1
        else:
            rows.append(row)
    return rows, {**skipped, "bytes": downloaded}


def resume(partial_dir: Path, need: int, exclude_sha: set, min_side: int):
    """Pick up a run that was cut off (e.g. a Colab disconnect) from its saved batches.

    The row-group order is fixed by the seed, so skipping the batches already done gives exactly
    the same result as an uninterrupted run.

    Args:
        partial_dir: The split's partial-<split> folder.
        need: Images needed per class.
        exclude_sha: Hashes of images in earlier splits.
        min_side: The smallest allowed shorter side, in pixels.

    Returns:
        (rows, stats, batches done), or None to start fresh (no saved run, or different settings).

    Side effect: prints what it found.
    """
    progress_path = partial_dir / "progress.json"
    # No unfinished run.
    if not progress_path.exists():
        return None
    progress = json.loads(progress_path.read_text())
    # The saved run used other settings, so its batches can't be reused.
    if (
        progress["need"] != need
        or progress["exclude_count"] != len(exclude_sha)
        or progress.get("min_side", MIN_SOURCE_SIDE) != min_side
    ):
        print("  Found an unfinished run with different settings; starting fresh.")
        return None
    files = [partial_dir / f"batch-{index:05d}.parquet" for index in range(progress["batches"])]
    rows = pd.concat(pd.read_parquet(path) for path in files).to_dict("records") if files else []
    print(
        f"  Resuming an unfinished run: {progress['batches']} batches, {len(rows):,} images already done."
    )
    return rows, progress["stats"], progress["batches"]


def start_collecting(stream, partial_dir: Path, need: int, exclude_sha: set, min_side: int):
    """Set up collect(): resume a cut-off run if there is one, otherwise start empty.

    Args:
        stream: The split's row-group iterator; groups already read are skipped on resume.
        partial_dir: The split's partial-<split> folder.
        need: Images needed per class.
        exclude_sha: Hashes of images in earlier splits.
        min_side: The smallest allowed shorter side, in pixels.

    Returns:
        (rows, stats, batches_done, seen): the rows so far, the read statistics, the number of
        batches already saved, and the hashes already used (including exclude_sha).

    Side effect: may delete and recreates partial_dir; advances stream on resume.
    """
    rows, seen = [], set(exclude_sha)
    stats = {
        "row_groups": 0,
        "bytes": 0,
        "duplicate": 0,
        "in_train": 0,
        "excluded_model": 0,
        "too_small": 0,
        "unreadable": 0,
        "failed_groups": 0,
    }
    batches_done = 0
    previous = resume(partial_dir, need, exclude_sha, min_side)
    # Continue the saved run, or clear out any old one.
    if previous:
        rows, stats, batches_done = previous
        seen |= {row["image_sha256"] for row in rows}
        # Skip the row groups already read.
        for _ in islice(stream, stats["row_groups"]):
            pass
    else:
        shutil.rmtree(partial_dir, ignore_errors=True)
    partial_dir.mkdir(parents=True, exist_ok=True)
    return rows, stats, batches_done, seen


def add_new_rows(group_rows, stats, seen, exclude_sha, counts, need) -> list[dict]:
    """Keep a group's rows that are new and whose class still needs images.

    Args:
        group_rows: Prepared rows from one row group.
        stats: Read statistics; duplicate and in_train are counted here.
        seen: Hashes already used; new rows' hashes are added.
        exclude_sha: Hashes of images in earlier splits.
        counts: Images kept so far per label; updated.
        need: Images needed per class.

    Returns:
        The rows kept.
    """
    new_rows = []
    # Check each row against what is already kept.
    for row in group_rows:
        # Already used: in an earlier split ("in_train": train, or train/validation for test),
        # or a repeat within this split. Otherwise keep it if its class isn't full yet.
        if row["image_sha256"] in seen:
            stats["in_train" if row["image_sha256"] in exclude_sha else "duplicate"] += 1
        elif counts[row["label"]] < need:
            seen.add(row["image_sha256"])
            new_rows.append(row)
            counts[row["label"]] += 1
    return new_rows


def save_batch(partial_dir, new_rows, batches_done, need, exclude_sha, min_side, stats) -> None:
    """Save one batch, then the progress note, so a cut-off never leaves a half batch.

    Args:
        partial_dir: The split's partial-<split> folder.
        new_rows: The rows kept from this batch.
        batches_done: Batches saved before this one (this batch's number).
        need, exclude_sha, min_side: The run's settings, recorded for resume().
        stats: The read statistics so far.

    Side effect: writes batch-<n>.parquet and progress.json.
    """
    pd.DataFrame(new_rows, columns=COLUMNS).to_parquet(
        partial_dir / f"batch-{batches_done:05d}.parquet", index=False
    )
    (partial_dir / "progress.json").write_text(
        json.dumps(
            {
                "need": need,
                "exclude_count": len(exclude_sha),
                "min_side": min_side,
                "batches": batches_done + 1,
                "stats": stats,
            }
        )
    )


def collect(
    fs: HfFileSystem,
    split: str,
    per_class: int,
    exclude_sha: set,
    min_side: int,
    workers: int,
    out_dir: Path,
) -> tuple[pd.DataFrame, dict]:
    """Read row groups until each class has per_class * MARGIN usable, unique images.

    Each batch is saved to <out-dir>/partial-<split>/ as it finishes, so a run that is cut off
    continues where it stopped when started again with the same settings.

    Args:
        fs: A Hugging Face file system.
        split: The split being built.
        per_class: Images wanted per class after balancing.
        exclude_sha: Hashes of images in earlier splits, which are not used again.
        min_side: The smallest allowed shorter side, in pixels.
        workers: Row groups downloaded at the same time.
        out_dir: The output folder.

    Returns:
        (rows, stats): the collected images and the read statistics.

    Side effect: downloads from OpenFake, writes the partial folder and prints progress.
    """
    need = math.ceil(per_class * MARGIN)
    stream = row_groups(fs, split_files(fs, split), random.Random(f"{SEED}-{split}"))
    partial_dir = out_dir / f"partial-{split}"
    rows, stats, batches_done, seen = start_collecting(
        stream, partial_dir, need, exclude_sha, min_side
    )
    counts = {label: sum(row["label"] == label for row in rows) for label in (REAL_LABEL, AI_LABEL)}

    # out_of_groups: set when OpenFake has no more row groups, which ends the loop early.
    out_of_groups = False
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Read batches of row groups until both classes are full or the groups run out.
        while min(counts.values()) < need and not out_of_groups:
            batch = list(islice(stream, BATCH_GROUPS))
            # An empty batch means every row group has been read.
            if not batch:
                print("  Ran out of row groups before reaching the target.")
                out_of_groups = True
            else:
                new_rows = []
                # Add each group's results, in the batch's order.
                for group_rows, group_stats in pool.map(
                    lambda path_group: process_group(fs, *path_group, split, min_side), batch
                ):
                    # Add up the skip counts and bytes.
                    for key in (
                        "excluded_model",
                        "too_small",
                        "unreadable",
                        "failed_groups",
                        "bytes",
                    ):
                        stats[key] += group_stats[key]
                    new_rows += add_new_rows(group_rows, stats, seen, exclude_sha, counts, need)
                stats["row_groups"] += len(batch)
                rows += new_rows
                save_batch(partial_dir, new_rows, batches_done, need, exclude_sha, min_side, stats)
                batches_done += 1
                print(
                    f"  {stats['row_groups']:>5} row groups ({stats['bytes'] / BYTES_PER_GB:.1f} GB): "
                    f"real {counts[REAL_LABEL]:,} / AI {counts[AI_LABEL]:,} of {need:,} each"
                )
    return pd.DataFrame(rows, columns=COLUMNS), stats


def balance(df: pd.DataFrame, per_class: int) -> pd.DataFrame:
    """Make real and AI counts equal; within each, take an equal share per generator or source.

    Args:
        df: The collected images.
        per_class: Images wanted per class (fewer if a class has fewer).

    Returns:
        The balanced images, shuffled (seeded).
    """
    per_class = min(
        per_class, *[int((df["label"] == label).sum()) for label in (REAL_LABEL, AI_LABEL)]
    )
    parts = []
    # Balance each class separately.
    for label in (REAL_LABEL, AI_LABEL):
        group = df[df["label"] == label]
        quota = water_fill(group["model"].value_counts().to_dict(), per_class)
        # Take each generator's (or source's) quota at random.
        for model, count in sorted(quota.items()):
            rows = group[group["model"] == model].sort_values("image_sha256")
            parts.append(rows.sample(n=count, random_state=SEED))
    return pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)


def save(df: pd.DataFrame, out_dir: Path, split: str) -> None:
    """Write a split as <split>-00000.parquet, ... with 2,000 rows each, replacing old files.

    Args:
        df: The split's images.
        out_dir: The output folder.
        split: The split's name.

    Side effect: deletes the split's old files and writes the new ones.
    """
    # Remove old shards first, in case the new split has fewer.
    for old in out_dir.glob(f"{split}-*.parquet"):
        old.unlink()
    # One file per 2,000 rows.
    for shard, start in enumerate(range(0, len(df), SHARD_ROWS)):
        df.iloc[start : start + SHARD_ROWS].to_parquet(
            out_dir / f"{split}-{shard:05d}.parquet", index=False
        )


def summary(df: pd.DataFrame, stats: dict) -> dict:
    """Summarize a built split for manifest.json.

    Args:
        df: The split's images.
        stats: The read statistics from collect().

    Returns:
        Counts by label, source, generator and type, plus what was read and skipped.
    """
    real, ai = df[df["label"] == REAL_LABEL], df[df["label"] == AI_LABEL]
    return {
        "images": len(df),
        "real": len(real),
        "ai": len(ai),
        "real_by_source": real["model"].value_counts().to_dict(),
        "ai_by_generator": ai["model"].value_counts().to_dict(),
        "ai_by_type": ai["type"].value_counts().to_dict(),
        "read": {
            "gb_downloaded": round(stats["bytes"] / BYTES_PER_GB, 2),
            **{key: value for key, value in stats.items() if key != "bytes"},
        },
    }


def split_shas(out_dir: Path, splits: tuple[str, ...]) -> set:
    """Collect the image_sha256 of every image already prepared for these splits.

    Args:
        out_dir: The output folder.
        splits: The splits to read.

    Returns:
        The set of hashes (empty if none of the splits has been built).
    """
    files = [path for split in splits for path in sorted(out_dir.glob(f"{split}-*.parquet"))]
    # None of these splits has been built yet.
    if not files:
        return set()
    return set(
        pd.concat(pd.read_parquet(path, columns=["image_sha256"]) for path in files)["image_sha256"]
    )


def update_manifest_settings(manifest: dict) -> None:
    """Record the run's dataset, seed and preprocessing settings in the manifest.

    Args:
        manifest: The manifest so far; changed in place.
    """
    manifest.update(
        {
            "created": date.today().isoformat(),
            "dataset": "ComplexDataLab/OpenFake (core)",
            "dataset_revision": REVISION,
            "seed": SEED,
            "label_meaning": {"0": "real", "1": "AI"},
            "excluded_models": sorted(EXCLUDED_MODELS),
            "min_source_side": MIN_SOURCE_SIDE,
            "preprocess": {
                **SETTINGS,
                "train": "random values per image",
                "validation": "fixed values",
                "test": "fixed values",
            },
        }
    )


def build_split(args, fs, split, per_class, min_side, manifest, manifest_path) -> None:
    """Collect, balance and save one split, and record it in the manifest.

    Args:
        args: The command-line options (out_dir, workers).
        fs: A Hugging Face file system.
        split: The split to build.
        per_class: Images wanted per class.
        min_side: The smallest allowed shorter side, in pixels.
        manifest: The manifest; the split's entry is added.
        manifest_path: Where manifest.json is written.

    Side effect: downloads from OpenFake, writes the split's files and manifest.json,
    removes the partial folder, and prints a summary.
    """
    exclude = {
        "train": set(),
        "validation": split_shas(args.out_dir, ("train",)),
        "test": split_shas(args.out_dir, ("train", "validation")),
    }[split]
    df, stats = collect(fs, split, per_class, exclude, min_side, args.workers, args.out_dir)
    df = balance(df, per_class)
    save(df, args.out_dir, split)
    manifest[split] = {
        "requested_per_class": per_class,
        "min_side": min_side,
        **summary(df, stats),
    }
    # Written after each split, in case the run is cut off
    manifest_path.write_text(json.dumps(manifest, indent=2))
    shutil.rmtree(args.out_dir / f"partial-{split}", ignore_errors=True)
    print(
        f"  Kept {manifest[split]['real']:,} real + {manifest[split]['ai']:,} AI images "
        f"from {len(manifest[split]['ai_by_generator'])} generators. Skipped: "
        + ", ".join(
            f"{key} {value:,}" for key, value in stats.items() if key not in ("row_groups", "bytes")
        )
    )


def main():
    """Build the requested splits (train and validation by default) and write the manifest.

    Raises:
        SystemExit: If test is requested before validation has been built.

    Side effect: downloads from OpenFake and writes the splits and manifest.json to --out-dir.
    """
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    manifest_path = args.out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    update_manifest_settings(manifest)
    per_class = {
        "train": args.train_per_class,
        "validation": args.validation_per_class,
        "test": args.test_per_class,
    }
    # Test must exclude images in train and validation, so those come first.
    if "test" in args.splits and not any(args.out_dir.glob("validation-*.parquet")):
        raise SystemExit(
            "Build train and validation first: test images that also appear in them are dropped."
        )

    # built_train: set once train is rebuilt, so validation is rebuilt too (it excludes train).
    built_train = False
    # Build the requested splits in order: train, validation, test.
    for split in [name for name in ALL_SPLITS if name in args.splits]:
        print(f"\n=== {split}: {per_class[split]:,} real + {per_class[split]:,} AI ===")
        min_side = args.test_min_side if split == "test" else MIN_SOURCE_SIDE
        done = (
            manifest.get(split, {}).get("requested_per_class") == per_class[split]
            and manifest.get(split, {}).get("min_side", MIN_SOURCE_SIDE) == min_side
            and any(args.out_dir.glob(f"{split}-*.parquet"))
        )
        # Skip a split already built with these settings, unless asked to redo it.
        if done and not args.redo and not (split == "validation" and built_train):
            print("  Already built with these settings; skipping (use --redo to rebuild).")
        else:
            build_split(args, fs, split, per_class[split], min_side, manifest, manifest_path)
            built_train = built_train or split == "train"

    manifest_path.write_text(json.dumps(manifest, indent=2))
    next_script = (
        "image/evaluate_test.py" if args.splits == ["test"] else "image/check_shortcuts.py"
    )
    print(f"\nSaved to {args.out_dir}. Next: .venv/bin/python {next_script}")


if __name__ == "__main__":
    main()
