"""Final exam: score the held-out OpenFake test set ONCE with the saved calibration and cutoff.

Nothing is fitted or tuned here. It uses exactly what calibrate.py saved in calibration.json and
the head in head.pt, so these are the honest numbers for the report (SRS 5.4.9: F1 >= 0.75,
SRS 5.4.21: false-positive rate <= 10%). Run it only when the model, calibration and cutoff are
final: changing anything after seeing these results makes them optimistic.

The test set is out-of-distribution by design (DATASETS.md): its AI images come only from
generators never used in train or validation, and its real images from DOCCI and ImageNet
instead of LAION and Pexels. It is prepared like validation by prepare_data.py --splits test.

What it does:
  1. Checks: no test image is also in train or validation (same image_sha256), and which test
     generators, if any, were seen in train or validation.
  2. Runs CLIP once on every test image (a GPU makes it quick): its 512 features and its style
     (photo, illustration, render, graphic), the same way as for train and validation.
     The features are saved to <data-dir>/features/test.npy so a crash doesn't redo this.
  3. Scores: logit = head(features), estimate = 1 / (1 + exp(-(a * logit + b))), AI if >= cutoff.
  4. Prints F1, false-positive rate, recall, precision, accuracy and AUC with PASS/FAIL on the
     targets, next to validation; then results by real source, by style and by generator,
     calibration on test (ECE, log loss) and how sure the model was when wrong.
  5. Saves test_results.json, test_scores.csv, reliability_test.png and contact sheets of the
     mistakes (test_errors/) to the model folder.

Refuses to run a second time (test_results.json exists) unless you pass --force.

Run from the ml folder, after prepare_data.py --splits test and calibrate.py:
    python image/evaluate_test.py --model-dir /content/drive/MyDrive/RealEye/models/image/<model folder> \\
        --data-dir /content/drive/MyDrive/RealEye/data/image
"""

import argparse
import io
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from calibrate import calibration_bins, ece, metrics, nll, print_bins_table, save_chart, sigmoid
from check_shortcuts import auc, contact_sheet
from extract_features import encode
from label_styles import CLIP_MODEL, CLIP_REVISION, STYLES
from PIL import Image
from train_clip import load_head

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "image"
SEED = 42
TARGET_F1, TARGET_FPR = 0.75, 0.10
REAL_LABEL, AI_LABEL = 0, 1
FEATURE_DIM = 512  # numbers per image from CLIP's projected image features
LOGIT_SCALE = 100  # CLIP's usual scale on image-text similarity before softmax (as label_styles.py)
BYTES_PER_KB = 1024
CONFIDENCE_LEVELS = (0.9, 0.99)  # "how sure was it when wrong" thresholds
SHEET_IMAGES = 16  # images per contact sheet


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace with model_dir, data_dir, batch_size and force.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir", type=Path, required=True, help="folder with head.pt and calibration.json"
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DATA_DIR, help="folder with the prepared test-*.parquet"
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--force", action="store_true", help="run again even though test results exist"
    )
    return parser.parse_args()


def read_split(data_dir: Path, split: str, columns=None) -> pd.DataFrame:
    """Read all of a prepared split's parquet files.

    Args:
        data_dir: The data folder.
        split: "train", "validation" or "test".
        columns: Columns to read (None = all).

    Returns:
        The split's rows, or an empty DataFrame if it hasn't been prepared.
    """
    files = sorted(data_dir.glob(f"{split}-*.parquet"))
    # The split hasn't been built.
    if not files:
        return pd.DataFrame(columns=columns or [])
    return pd.concat(pd.read_parquet(path, columns=columns) for path in files).reset_index(
        drop=True
    )


def run_clip(test: pd.DataFrame, batch_size: int) -> tuple[np.ndarray, pd.DataFrame]:
    """Run CLIP on every test image: its 512 features and its style probabilities.

    Args:
        test: The test images (image and row_id columns).
        batch_size: Images per encoder call.

    Returns:
        (features, info): float16 features of shape (images, 512), and row_id plus p_<style>
        per image.

    Side effect: loads CLIP and prints progress.
    """
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running CLIP on {len(test):,} test images ({device})...")
    model = CLIPModel.from_pretrained(CLIP_MODEL, revision=CLIP_REVISION).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL, revision=CLIP_REVISION)
    with torch.no_grad():
        text = processor(text=list(STYLES.values()), return_tensors="pt", padding=True).to(device)
        text_features = model.get_text_features(**text).float()
        text_features = (text_features / text_features.norm(dim=-1, keepdim=True)).cpu()

    out = np.zeros((len(test), FEATURE_DIM), dtype=np.float16)
    # Encode in batches.
    for start in range(0, len(test), batch_size):
        batch = [
            Image.open(io.BytesIO(data)).convert("RGB")
            for data in test["image"].iloc[start : start + batch_size]
        ]
        # Same encoding as extract_features.py
        out[start : start + len(batch)] = encode(batch, model, processor, device)
        print(f"\r  {min(start + batch_size, len(test)):,} / {len(test):,}", end="")
    print()
    normalized = torch.from_numpy(out.astype(np.float32))
    normalized = normalized / normalized.norm(dim=-1, keepdim=True)
    probs = (LOGIT_SCALE * normalized @ text_features.T).softmax(dim=-1).numpy()
    info = pd.DataFrame(probs, columns=[f"p_{name}" for name in STYLES])
    info.insert(0, "row_id", test["row_id"].to_numpy())
    return out, info


def clip_features(
    test: pd.DataFrame, data_dir: Path, batch_size: int
) -> tuple[np.ndarray, pd.DataFrame]:
    """Get 512 CLIP features and style probabilities per test image, computed once and cached.

    Args:
        test: The test images.
        data_dir: The data folder; the cache is <data_dir>/features/test.npy and test.parquet.
        batch_size: Images per encoder call.

    Returns:
        (features, info): float32 features of shape (images, 512), and row_id plus p_<style>.

    Side effect: may run CLIP and write the cache files.
    """
    features_dir = data_dir / "features"
    npy, info_path = features_dir / "test.npy", features_dir / "test.parquet"
    # Reuse the cache if it is for exactly these images.
    if npy.exists() and info_path.exists():
        info = pd.read_parquet(info_path)
        # Same images in the same order.
        if list(info["row_id"]) == list(test["row_id"]):
            print(f"Using saved CLIP features ({npy}).")
            return np.load(npy).astype(np.float32), info
        print("Saved test features don't match the prepared test images; running CLIP again.")

    out, info = run_clip(test, batch_size)
    features_dir.mkdir(exist_ok=True)
    np.save(npy, out)
    info.to_parquet(info_path, index=False)
    return out.astype(np.float32), info


def training_validation_loss(model_dir: Path) -> dict | None:
    """Look up the saved head's validation loss when it was chosen (lowest of all rounds).

    Args:
        model_dir: The model folder (config.json and metrics.json from train_clip.py).

    Returns:
        Dict with loss, weight_decay and round, or None if the files don't have it.
    """
    try:
        chosen = json.loads((model_dir / "config.json").read_text())["chosen"]
        history = json.loads((model_dir / "metrics.json").read_text())[
            "validation_loss_by_weight_decay"
        ]
        losses = history[str(float(chosen["weight_decay"]))]
        return {
            "loss": float(losses[chosen["epoch"] - 1]),
            "weight_decay": chosen["weight_decay"],
            "round": chosen["epoch"],
        }
    except (OSError, KeyError, IndexError, ValueError):
        return None


def summary_line(result):
    """Format a metrics() dict as one line.

    Args:
        result: Dict with f1, false_positive_rate, recall, precision and accuracy.

    Returns:
        The formatted line.
    """
    return (
        f"F1 {result['f1']:.3f} | false-positive rate {result['false_positive_rate']:.1%} | "
        f"recall {result['recall']:.1%} | precision {result['precision']:.1%} | "
        f"accuracy {result['accuracy']:.1%}"
    )


def balanced(df):
    """Take equal numbers of real and AI images (the smaller class's count).

    Args:
        df: Rows with a "label" column.

    Returns:
        The balanced sample (random, seeded).
    """
    count = int(df["label"].value_counts().min())
    return pd.concat(
        [
            df[df["label"] == label].sample(n=count, random_state=SEED)
            for label in (REAL_LABEL, AI_LABEL)
        ]
    )


def load_calibration(args) -> tuple[dict, Path]:
    """Read calibration.json, refusing to run if it is missing, not Platt, or already tested.

    Args:
        args: The command-line options (model_dir, force).

    Returns:
        (cal, out_path): the calibration, and where test_results.json goes.

    Raises:
        SystemExit: If calibration.json is missing or not Platt, or test_results.json
        exists without --force.

    Side effect: prints the calibration being used.
    """
    cal_path, out_path = args.model_dir / "calibration.json", args.model_dir / "test_results.json"
    # Calibration must come first.
    if not cal_path.exists():
        sys.exit(f"No calibration.json in {args.model_dir}. Run calibrate.py first.")
    # The test set is used once, unless the user insists.
    if out_path.exists() and not args.force:
        sys.exit(
            f"{out_path} already exists: this model was already tested.\n"
            "The test set should be used once. Changing anything after seeing test results makes them\n"
            "optimistic. To run again anyway (e.g. the first run crashed or used the wrong files), add --force."
        )
    cal = json.loads(cal_path.read_text())
    # calibrate.py always stores Platt numbers; anything else is an old file.
    if cal.get("method") != "platt":
        sys.exit(
            f"calibration.json method is {cal.get('method')!r}; expected 'platt'. Rerun calibrate.py."
        )
    print(
        f"Using {cal.get('fitted_method', 'platt')} calibration (a = {cal['a']:.3f}, b = {cal['b']:.3f}) "
        f"and cutoff {cal['cutoff']:.4f} from {cal_path.name}"
    )
    return cal, out_path


def run_checks(data_dir: Path, test: pd.DataFrame) -> dict:
    """Section 1: check for test images and generators already used in train or validation.

    Args:
        data_dir: The data folder.
        test: The test images.

    Returns:
        Dict with leaked (boolean Series), test_generators (set) and overlap (sorted list).

    Side effect: prints the checks.
    """
    earlier = pd.concat(
        [
            read_split(data_dir, split, ["image_sha256", "label", "model"])
            for split in ("train", "validation")
        ]
    )
    leaked = test["image_sha256"].isin(set(earlier["image_sha256"]))
    seen_generators = set(earlier[earlier["label"] == AI_LABEL]["model"])
    test_generators = set(test[test["label"] == AI_LABEL]["model"])
    overlap = sorted(test_generators & seen_generators)
    print("\n=== 1. Checks ===")
    print(
        f"Test images also in train or validation: {int(leaked.sum()):,}"
        + ("  (none: the model has not seen these images)" if not leaked.any() else "")
    )
    print(
        f"Test generators: {len(test_generators)}; also used in train or validation: "
        + (", ".join(overlap) if overlap else "none (all unseen, as expected)")
    )
    return {"leaked": leaked, "test_generators": test_generators, "overlap": overlap}


def score_test(test: pd.DataFrame, args, cal: dict) -> pd.DataFrame:
    """Sections 2-3: add CLIP styles, file size, and the head's logit and calibrated estimate.

    Args:
        test: The test images.
        args: The command-line options (data_dir, batch_size, model_dir).
        cal: The calibration (a, b).

    Returns:
        The test rows with p_<style>, style, kb, logit and estimate columns.

    Side effect: may run CLIP (see clip_features()).
    """
    print()
    features, info = clip_features(test, args.data_dir, args.batch_size)
    style_cols = [f"p_{name}" for name in STYLES]
    test = test.merge(info, on="row_id", how="left")
    test["style"] = test[style_cols].idxmax(axis=1).str.removeprefix("p_")
    test["kb"] = test["image"].map(len) / BYTES_PER_KB

    normalized = torch.from_numpy(features)
    normalized = normalized / normalized.norm(dim=-1, keepdim=True)  # as in train_clip.load
    head, scale = load_head(args.model_dir / "head.pt", normalized.shape[-1])
    with torch.no_grad():
        logits = head((normalized - scale["mean"]) / scale["std"]).squeeze(1).numpy()
    test["logit"] = logits
    test["estimate"] = sigmoid(cal["a"] * logits + cal["b"])
    return test


def report_results(test, counts, cal, leaked) -> dict:
    """Print section 2 of the results: metrics at the saved cutoff, with PASS/FAIL.

    Args:
        test: The scored test rows.
        counts: Images per label.
        cal: The calibration (cutoff and validation numbers).
        leaked: Boolean Series of test images also in train or validation.

    Returns:
        Dict with overall, balanced (None if already 50/50), f1_pass, fpr_pass, validation
        and no_leak (None if nothing leaked).

    Side effect: prints to stdout.
    """
    cutoff = cal["cutoff"]
    estimates, labels = test["estimate"].to_numpy(), test["label"].to_numpy()
    overall = {
        **metrics(estimates, labels, cutoff),
        "auc": float(auc(test["estimate"], test["label"])),
    }
    print("\n=== 2. Test results at the saved cutoff ===")
    print(f"All {len(test):,} images: {summary_line(overall)} | AUC {overall['auc']:.3f}")
    bal_metrics = None
    # A 50/50 row is only needed when the test set isn't already balanced.
    if counts.get(REAL_LABEL, 0) != counts.get(AI_LABEL, 0):
        bal = balanced(test)
        bal_metrics = {
            **metrics(bal["estimate"].to_numpy(), bal["label"].to_numpy(), cutoff),
            "rows": len(bal),
        }
        print(f"Balanced {len(bal):,} (50/50): {summary_line(bal_metrics)}")
    f1_pass, fpr_pass = overall["f1"] >= TARGET_F1, overall["false_positive_rate"] <= TARGET_FPR
    print(
        f"\nF1 >= {TARGET_F1} (SRS 5.4.9):                 {'PASS' if f1_pass else 'FAIL'} ({overall['f1']:.3f})"
    )
    print(
        f"False-positive rate <= {TARGET_FPR:.0%} (SRS 5.4.21):  "
        f"{'PASS' if fpr_pass else 'FAIL'} ({overall['false_positive_rate']:.1%})"
    )
    validation = cal.get("metrics_on_half_a_at_cutoff")
    # Older calibration files have no validation numbers.
    if validation:
        print(f"\nValidation (half A) for comparison: {summary_line(validation)}")
    no_leak = None
    # Re-measure without leaked images, if there are any.
    if leaked.any():
        kept = test[~leaked.to_numpy()]
        no_leak = metrics(kept["estimate"].to_numpy(), kept["label"].to_numpy(), cutoff)
        print(f"Without the {int(leaked.sum()):,} leaked images: {summary_line(no_leak)}")
    return {
        "overall": overall,
        "balanced": bal_metrics,
        "f1_pass": f1_pass,
        "fpr_pass": fpr_pass,
        "validation": validation,
        "no_leak": no_leak,
    }


def report_false_alarms(real: pd.DataFrame) -> tuple[dict, dict]:
    """Print section 3: real images wrongly flagged, by source and by source and style.

    Args:
        real: The real test images, with flagged and estimate columns.

    Returns:
        (by_source, by_source_and_style) for test_results.json.

    Side effect: prints to stdout.
    """
    false_alarm_count = int(real["flagged"].sum())
    print("\n=== 3. Real images wrongly flagged as AI, by source and style ===")
    by_source = {}
    # One line per real source.
    for name, group in real.groupby("model"):
        by_source[name] = {
            "images": len(group),
            "flagged": int(group.flagged.sum()),
            "false_positive_rate": float(group.flagged.mean()),
            "average_estimate": float(group.estimate.mean()),
        }
        print(
            f"  {name:<10} {group.flagged.mean():>6.1%}  ({int(group.flagged.sum())} of {len(group)})   "
            f"average estimate {group.estimate.mean():.2f}"
        )
    by_source_and_style = {}
    # One line per source and style.
    for (source, style), group in real.groupby(["model", "style"]):
        by_source_and_style[f"{source}/{style}"] = {
            "images": len(group),
            "false_positive_rate": float(group.flagged.mean()),
        }
        share = group.flagged.sum() / false_alarm_count if false_alarm_count else 0
        print(
            f"  {source:<10} {style:<13} {group.flagged.mean():>6.1%}  "
            f"({int(group.flagged.sum())} of {len(group)}; {share:.0%} of all false alarms)"
        )
    return by_source, by_source_and_style


def report_recall(ai: pd.DataFrame) -> tuple[dict, pd.DataFrame, dict]:
    """Print section 4: AI images caught, by style, by generator and by generator type.

    Args:
        ai: The AI test images, with a flagged column.

    Returns:
        (by_style, by_generator, by_type): by_generator is a DataFrame sorted worst first;
        by_type is empty if the data has no generator types.

    Side effect: prints to stdout.
    """
    print("\n=== 4. AI images caught (recall), by style and by generator ===")
    by_style = {}
    # One line per style.
    for name, group in ai.groupby("style"):
        by_style[name] = {"images": len(group), "recall": float(group.flagged.mean())}
        print(
            f"  {name:<13} {group.flagged.mean():>6.1%}  ({int(group.flagged.sum())} of {len(group)})"
        )
    by_generator = ai.groupby("model").agg(images=("flagged", "size"), caught=("flagged", "sum"))
    by_generator["recall"] = by_generator["caught"] / by_generator["images"]
    by_generator = by_generator.sort_values("recall")
    print("By generator (worst first; small groups vary a lot by chance):")
    # One line per generator.
    for name, row in by_generator.iterrows():
        print(f"  {name:<40} {row.recall:>6.1%}  ({int(row.caught)} of {int(row.images)})")
    by_type = {}
    # Generator types are only shown when the data has them.
    if "type" in ai and ai["type"].notna().any():
        print("By generator type:")
        # One line per type.
        for name, group in ai.groupby("type"):
            by_type[name] = {"images": len(group), "recall": float(group.flagged.mean())}
            print(
                f"  {name:<10} {group.flagged.mean():>6.1%}  ({int(group.flagged.sum())} of {len(group)})"
            )
    return by_style, by_generator, by_type


def report_calibration(test, cal, model_dir: Path) -> dict:
    """Print section 5: calibration on test and how sure the model was when wrong.

    Args:
        test: The scored test rows.
        cal: The calibration (cutoff and validation numbers).
        model_dir: The model folder (for the training validation loss).

    Returns:
        Dict with ece, log_loss, val_b, val_b_raw, training_val, wrong (count) and confident.

    Side effect: prints to stdout.
    """
    labels, estimates = test["label"].to_numpy(), test["estimate"].to_numpy()
    raw = sigmoid(test["logit"].to_numpy())
    print("\n=== 5. Calibration and overconfidence on test ===")
    ece_raw, ece_cal = ece(raw, labels), ece(estimates, labels)
    loss_raw, loss_cal = nll(raw, labels), nll(estimates, labels)
    print(f"{'':<14}{'ECE':>8}{'Log loss':>11}")
    print(f"{'Raw':<14}{ece_raw:>8.3f}{loss_raw:>11.4f}")
    print(f"{'Calibrated':<14}{ece_cal:>8.3f}{loss_cal:>11.4f}")
    val_b = cal.get("on_half_b", {}).get("Platt")
    val_b_raw = cal.get("on_half_b", {}).get("Raw")
    # Compare with validation half B when calibration.json recorded it.
    if val_b:
        print(
            f"Validation half B, calibrated: ECE {val_b['ece']:.3f}, log loss {val_b['log_loss']:.4f}"
            + (
                f" (raw: ECE {val_b_raw['ece']:.3f}, log loss {val_b_raw['log_loss']:.4f})"
                if val_b_raw
                else ""
            )
        )
    training_val = training_validation_loss(model_dir)
    # Also the loss train_clip.py saw, when its files are there.
    if training_val:
        print(
            f"Validation loss during training (raw, all validation, chosen round): {training_val['loss']:.4f} "
            f"(weight decay {training_val['weight_decay']}, round {training_val['round']})"
        )
    print(
        "Compare calibrated with calibrated and raw with raw. Higher on test = more often confidently wrong."
    )
    print_bins_table({"Raw": raw, "Calibrated": estimates}, labels)
    wrong = (estimates >= cal["cutoff"]) != (labels == AI_LABEL)
    # Estimate given to the wrong answer
    sure = np.where(labels[wrong] == REAL_LABEL, estimates[wrong], 1 - estimates[wrong])
    confident = {
        f"over_{level}": float((sure > level).mean()) if wrong.any() else 0.0
        for level in CONFIDENCE_LEVELS
    }
    print(
        f"\nWrong answers at the cutoff: {int(wrong.sum()):,} of {len(labels):,}; "
        f"{confident['over_0.9']:.0%} of them over 90% sure, {confident['over_0.99']:.0%} over 99% sure"
    )
    return {
        "ece": {"raw": ece_raw, "calibrated": ece_cal},
        "log_loss": {"raw": loss_raw, "calibrated": loss_cal},
        "val_b": val_b,
        "val_b_raw": val_b_raw,
        "training_val": training_val,
        "wrong": int(wrong.sum()),
        "confident": confident,
    }


def build_record(args, cal, test, counts, checks, results, groups, calibration) -> dict:
    """Assemble test_results.json.

    Args:
        args: The command-line options (model_dir).
        cal: The calibration.
        test: The scored test rows.
        counts: Images per label.
        checks: From run_checks().
        results: From report_results().
        groups: (by_source, by_source_and_style, by_style, by_generator, by_type).
        calibration: From report_calibration().

    Returns:
        The record, ready to save as JSON.
    """
    by_source, by_source_and_style, by_style, by_generator, by_type = groups
    return {
        "model": args.model_dir.name,
        "evaluated": datetime.now().isoformat(timespec="seconds"),
        "calibration_used": {
            key: cal[key]
            for key in ("method", "fitted_method", "a", "b", "cutoff", "target_false_positive_rate")
            if key in cal
        },
        "test_rows": len(test),
        "test_real": int(counts.get(REAL_LABEL, 0)),
        "test_ai": int(counts.get(AI_LABEL, 0)),
        "checks": {
            "images_also_in_train_or_validation": int(checks["leaked"].sum()),
            "test_generators": len(checks["test_generators"]),
            "generators_seen_in_development": checks["overlap"],
        },
        "metrics": results["overall"],
        "metrics_balanced": results["balanced"],
        "metrics_without_leaked_images": results["no_leak"],
        "targets": {
            "f1": TARGET_F1,
            "false_positive_rate": TARGET_FPR,
            "f1_pass": results["f1_pass"],
            "fpr_pass": results["fpr_pass"],
        },
        "validation_for_comparison": {
            "metrics_half_a_at_cutoff": results["validation"],
            # ECE, log loss, Brier (calibrate.py)
            "half_b": {"calibrated": calibration["val_b"], "raw": calibration["val_b_raw"]},
            # raw logits, all validation (train_clip.py)
            "training_validation_loss": calibration["training_val"],
        },
        "false_positives_by_source": by_source,
        "false_positives_by_source_and_style": by_source_and_style,
        "recall_by_style": by_style,
        "recall_by_generator": {
            name: {"images": int(row.images), "recall": float(row.recall)}
            for name, row in by_generator.iterrows()
        },
        "recall_by_generator_type": by_type,
        "ece": calibration["ece"],
        "log_loss": calibration["log_loss"],
        "wrong_answers": calibration["wrong"],
        "confidence_of_wrong_answers": calibration["confident"],
    }


def sheet_title(row) -> str:
    """Label a contact-sheet image with its estimate, CLIP style and file size.

    Args:
        row: One image's row.

    Returns:
        For example "0.93 photo 41KB".
    """
    return f"{row.estimate:.2f} {row['style']} {row.kb:.0f}KB"


def save_files(model_dir: Path, test, real, ai) -> None:
    """Save test_scores.csv, reliability_test.png and contact sheets of the mistakes.

    Args:
        model_dir: The model folder.
        test: The scored test rows.
        real: The real test images, with a flagged column.
        ai: The AI test images, with a flagged column.

    Side effect: writes the files.
    """
    labels, estimates = test["label"].to_numpy(), test["estimate"].to_numpy()
    raw = sigmoid(test["logit"].to_numpy())
    test.sort_values("estimate", ascending=False)[
        ["row_id", "label", "model", "type", "style", "kb", "logit", "estimate"]
    ].to_csv(model_dir / "test_scores.csv", index=False)
    save_chart(
        model_dir / "reliability_test.png",
        {
            "Raw scores": calibration_bins(raw, labels),
            "Calibrated": calibration_bins(estimates, labels),
        },
        "Image model: reliability on the test set",
    )
    errors_dir = model_dir / "test_errors"
    errors_dir.mkdir(exist_ok=True)
    # The false alarms the model was most sure about, per real source.
    for source, group in real[real["flagged"]].groupby("model"):
        top = group.sort_values("estimate", ascending=False).head(SHEET_IMAGES)
        contact_sheet(
            list(top["image"]),
            [sheet_title(row) for _, row in top.iterrows()],
            errors_dir / f"false_alarms_{source}_top.png",
        )
    missed = ai[~ai["flagged"]].sort_values("estimate").head(SHEET_IMAGES)
    # The AI images it was most sure are real, if it missed any.
    if len(missed):
        contact_sheet(
            list(missed["image"]),
            [sheet_title(row) for _, row in missed.iterrows()],
            errors_dir / "missed_ai_top.png",
        )


def main():
    """Check, score and report on the test set, then save the results.

    Raises:
        SystemExit: See load_calibration(), or if the test set hasn't been prepared.

    Side effect: may run CLIP; prints a report and writes test_results.json, test_scores.csv,
    reliability_test.png and test_errors/ to the model folder.
    """
    args = parse_args()
    cal, out_path = load_calibration(args)

    test = read_split(args.data_dir, "test")
    # prepare_data.py --splits test must come first.
    if test.empty:
        sys.exit(f"No test-*.parquet in {args.data_dir}. Run prepare_data.py --splits test first.")
    counts = test["label"].value_counts()
    print(
        f"Test set: {len(test):,} images (real {counts.get(REAL_LABEL, 0):,} | AI {counts.get(AI_LABEL, 0):,}); "
        f"real sources: {', '.join(sorted(test[test.label == REAL_LABEL]['model'].unique()))}"
    )

    # 1. Checks.
    checks = run_checks(args.data_dir, test)

    # 2-3. CLIP features and styles; score with the saved head and calibration.
    test = score_test(test, args, cal)

    # 4. Results.
    results = report_results(test, counts, cal, checks["leaked"])
    labels = test["label"].to_numpy()
    flagged = test["estimate"].to_numpy() >= cal["cutoff"]
    real = test.assign(flagged=flagged)[labels == REAL_LABEL]
    ai = test.assign(flagged=flagged)[labels == AI_LABEL]
    by_source, by_source_and_style = report_false_alarms(real)
    by_style, by_generator, by_type = report_recall(ai)
    calibration = report_calibration(test, cal, args.model_dir)

    # 5. Save.
    groups = (by_source, by_source_and_style, by_style, by_generator, by_type)
    record = build_record(args, cal, test, counts, checks, results, groups, calibration)
    out_path.write_text(json.dumps(record, indent=2))
    save_files(args.model_dir, test, real, ai)
    print(
        f"\nSaved test_results.json, test_scores.csv, reliability_test.png and test_errors/ to {args.model_dir}"
    )


if __name__ == "__main__":
    main()
