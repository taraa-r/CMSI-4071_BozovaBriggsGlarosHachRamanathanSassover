"""Find out where a trained image model goes wrong on the validation set, before changing anything.

The first full run (INITIAL_TRAINING_RESULTS.md) flags many more LAION real images than Pexels
ones (15% vs. 5% at a 10% overall false-positive rate). Calibration can't fix that: it moves one
cutoff for every image. This script shows what the false alarms have in common, so the fix can
be chosen on purpose:
  - mostly graphics/renders        -> extend the style cap (label_styles.py) to those styles
  - mostly low-quality web photos  -> more LAION in train, or weight LAION mistakes more
  - images that look AI-made       -> probably label noise in LAION; document it

It prints:
  1. Real images by source and CLIP style: how many, how many flagged, share of all false alarms.
  2. AI images by style and by generator: how many the model catches (recall).
  3. How sure the model is when it's wrong, and whether false alarms differ in file size or style.
It saves to <model-dir>/errors/:
  false_alarms_<source>_top.png     the 16 real images the model is MOST sure are AI
  false_alarms_<source>_random.png  16 random false alarms (more typical than the top ones)
  correct_<source>_random.png       16 random real images it got right, for comparison
  missed_ai_top.png                 the 16 AI images the model is most sure are real
  errors.csv                        every false alarm and miss, with source, style, score, size

Only validation is used; the test set is never read. Needs no GPU and doesn't rerun CLIP: it
reads validation_scores.csv (from train_clip.py) and the prepared images (from prepare_data.py).

Run from the ml folder:
    python image/analyze_errors.py --model-dir PATH [--data-dir PATH] [--target-fpr 0.10 | --cutoff X]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from check_shortcuts import contact_sheet

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "image"
SEED = 42
REAL_LABEL, AI_LABEL = 0, 1
SHEET_IMAGES = 16  # images per contact sheet
VERY_SURE_SCORE = 0.9  # false alarms at or above this were "very sure"
VERY_UNSURE_SCORE = 0.1  # missed AI below this was "very sure it's real"


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace with model_dir, data_dir, target_fpr and cutoff.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir", type=Path, required=True, help="folder with validation_scores.csv"
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--target-fpr",
        type=float,
        default=0.10,
        help="put the cutoff where this share of real images is flagged (default 0.10)",
    )
    parser.add_argument(
        "--cutoff", type=float, default=None, help="use this cutoff instead of --target-fpr"
    )
    return parser.parse_args()


def load(args) -> pd.DataFrame:
    """Join the validation scores with the prepared images and (if present) the style scores.

    Args:
        args: The command-line options (model_dir, data_dir).

    Returns:
        One row per scored image, with its image bytes and p_<style> columns when available.

    Raises:
        SystemExit: If there are no prepared validation files.

    Side effect: prints a note if some scored images are missing from the prepared data.
    """
    scores = pd.read_csv(args.model_dir / "validation_scores.csv")
    files = sorted(args.data_dir.glob("validation-*.parquet"))
    # The images are needed for the contact sheets.
    if not files:
        raise SystemExit(f"No validation-*.parquet in {args.data_dir}; check --data-dir.")
    images = pd.concat(pd.read_parquet(path, columns=["row_id", "image"]) for path in files)
    df = scores.merge(images, on="row_id", how="left")
    styles_path = args.data_dir / "styles.parquet"
    # Style scores are optional extras.
    if styles_path.exists():
        probs = pd.read_parquet(
            styles_path,
            columns=["row_id", "split", "p_photo", "p_illustration", "p_render", "p_graphic"],
        )
        df = df.merge(
            probs[probs.split == "validation"].drop(columns="split"), on="row_id", how="left"
        )
    missing = df["image"].isna().sum()
    # Warn when the scores and the prepared data don't fully match.
    if missing:
        print(
            f"Note: {missing} scored images not found in the prepared data; they're left out of the sheets."
        )
    return df


def table(
    groups, rows: pd.DataFrame, flagged: pd.Series, total_flagged: int, label: str
) -> pd.DataFrame:
    """Count images and hits per group.

    Args:
        groups: Column name(s) to group by.
        rows: The images.
        flagged: Which of them count as hits (flagged or caught).
        total_flagged: All hits, for a "share of all" column; 0 leaves that column out.
        label: Name for the hit columns, e.g. "flagged".

    Returns:
        One row per group: images, hits, % hits and (optionally) share of all hits.
    """
    out = rows.assign(hit=flagged).groupby(groups).agg(images=("hit", "size"), count=("hit", "sum"))
    out[f"% {label}"] = (out["count"] / out.images).map("{:.1%}".format)
    # Only false alarms get the "share of all" column.
    if total_flagged:
        out["share of all"] = (out["count"] / total_flagged).map("{:.0%}".format)
    return out.rename(columns={"count": label})


def sheet_title(row) -> str:
    """Label a contact-sheet image with its score, CLIP style and file size.

    Args:
        row: One image's row.

    Returns:
        For example "0.93 photo 41KB".
    """
    return f"{row.score:.2f} {row['style']} {row.kb:.0f}KB"


def sheets(
    rows: pd.DataFrame,
    name: str,
    out_dir: Path,
    top_ascending: bool | None,
    random_too: bool = True,
):
    """Save contact sheets of the most extreme and/or random images from rows.

    Args:
        rows: The images to pick from (rows without image bytes are skipped).
        name: File name prefix: <name>_top.png and <name>_random.png.
        out_dir: Where to save.
        top_ascending: Sort order for the "top" sheet (True = lowest scores first);
            None = no top sheet.
        random_too: Also save a sheet of random images.

    Side effect: writes up to two PNGs.
    """
    rows = rows.dropna(subset=["image"])
    # Nothing to show.
    if rows.empty:
        return
    picks = []
    # The images the model was most sure about.
    if top_ascending is not None:
        picks.append(("top", rows.sort_values("score", ascending=top_ascending).head(SHEET_IMAGES)))
    # A random, more typical sample.
    if random_too:
        picks.append(("random", rows.sample(n=min(SHEET_IMAGES, len(rows)), random_state=SEED)))
    # One sheet per pick.
    for kind, sample in picks:
        contact_sheet(
            list(sample["image"]),
            [sheet_title(row) for _, row in sample.iterrows()],
            out_dir / f"{name}_{kind}.png",
        )


def report_groups(real, ai, false_alarm, caught) -> None:
    """Print sections 1 and 2: false alarms by source and style, and recall by style and generator.

    Args:
        real, ai: The real and AI validation images.
        false_alarm: Which real images were flagged.
        caught: Which AI images were flagged.

    Side effect: prints to stdout.
    """
    false_alarm_count = int(false_alarm.sum())
    print(
        f"\n=== 1. Real images wrongly flagged as AI: {false_alarm_count:,} of {len(real):,} "
        f"({false_alarm.mean():.1%}) ==="
    )
    print(
        table("model", real, false_alarm, false_alarm_count, "flagged")
        .rename_axis("source")
        .to_string()
    )
    print("\nBy source and style:")
    print(
        table(["model", "style"], real, false_alarm, false_alarm_count, "flagged")
        .rename_axis(["source", "style"])
        .to_string()
    )

    print(
        f"\n=== 2. AI images caught (recall): {int(caught.sum()):,} of {len(ai):,} ({caught.mean():.1%}) ==="
    )
    print(table("style", ai, caught, 0, "caught").to_string())
    print("\nBy generator (worst first):")
    by_gen = table("model", ai, caught, 0, "caught").rename_axis("generator")
    print(by_gen.loc[(by_gen["caught"] / by_gen.images).sort_values().index].to_string())


def report_mistakes(real, missed, cutoff) -> None:
    """Print section 3: how sure the model was when wrong, and how false alarms differ.

    Args:
        real: The real validation images.
        missed: The AI images scored below the cutoff.
        cutoff: The cutoff in use.

    Side effect: prints to stdout.
    """
    print("\n=== 3. What the mistakes look like ===")
    # One paragraph per real source that has false alarms.
    for source in sorted(real.model.unique()):
        rows = real[real.model == source]
        false_alarms, correct = rows[rows.score >= cutoff], rows[rows.score < cutoff]
        # A source with no false alarms has nothing to compare.
        if not false_alarms.empty:
            print(
                f"{source}: {len(false_alarms):,} false alarms; "
                f"{(false_alarms.score >= VERY_SURE_SCORE).mean():.0%} of them scored 0.9 or higher"
            )
            print(
                f"  median file size: false alarms {false_alarms.kb.median():.1f} KB "
                f"vs. correct {correct.kb.median():.1f} KB"
            )
            # Style scores are only there if styles.parquet was found.
            if "p_photo" in rows:
                print(
                    f"  median CLIP 'photo' score: false alarms {false_alarms.p_photo.median():.2f}"
                    f" vs. correct {correct.p_photo.median():.2f}"
                    "  (lower = looks less like a photo to CLIP)"
                )
    print(
        f"AI missed: {len(missed):,}; "
        f"{(missed.score < VERY_UNSURE_SCORE).mean():.0%} of them scored below 0.1"
    )


def save_errors(real, false_alarm, missed, cutoff, out_dir: Path) -> None:
    """Save the contact sheets and errors.csv.

    Args:
        real: The real validation images.
        false_alarm: Which real images were flagged.
        missed: The AI images scored below the cutoff.
        cutoff: The cutoff in use.
        out_dir: The errors folder.

    Side effect: writes PNGs and errors.csv, and prints where.
    """
    print(f"\nContact sheets in {out_dir}:")
    # False alarms and correct answers, per real source.
    for source in sorted(real.model.unique()):
        rows = real[real.model == source]
        sheets(rows[rows.score >= cutoff], f"false_alarms_{source}", out_dir, top_ascending=False)
        sheets(rows[rows.score < cutoff], f"correct_{source}", out_dir, top_ascending=None)
    sheets(missed, "missed_ai", out_dir, top_ascending=True, random_too=False)

    columns = ["row_id", "label", "model", "style", "kb", "score"]
    errors = pd.concat(
        [real[false_alarm].assign(error="false alarm"), missed.assign(error="missed AI")]
    )
    errors[["error", *columns]].sort_values(["error", "score"]).to_csv(
        out_dir / "errors.csv", index=False
    )
    print(f"  Saved {out_dir / 'errors.csv'}")


def main():
    """Report and save where the model goes wrong on validation at the chosen cutoff.

    Side effect: prints a report and writes <model-dir>/errors/.
    """
    args = parse_args()
    df = load(args)
    real, ai = df[df.label == REAL_LABEL], df[df.label == AI_LABEL]
    cutoff = (
        args.cutoff
        if args.cutoff is not None
        else float(np.quantile(real.score, 1 - args.target_fpr))
    )
    how = (
        "given"
        if args.cutoff is not None
        else f"puts {args.target_fpr:.0%} of real images above it"
    )
    print(f"Validation: {len(real):,} real | {len(ai):,} AI. Cutoff {cutoff:.3f} ({how}).")
    print("Labels on the contact sheets: score, CLIP style, file size.")

    false_alarm = real.score >= cutoff
    caught = ai.score >= cutoff
    report_groups(real, ai, false_alarm, caught)

    missed = ai[ai.score < cutoff]
    report_mistakes(real, missed, cutoff)

    out_dir = args.model_dir / "errors"
    out_dir.mkdir(exist_ok=True)
    save_errors(real, false_alarm, missed, cutoff, out_dir)


if __name__ == "__main__":
    main()
