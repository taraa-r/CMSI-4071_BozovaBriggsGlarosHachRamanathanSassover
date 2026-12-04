"""Final exam: score the held-out MAGE test set ONCE with the saved calibration and cutoff.

Nothing is fitted or tuned here. It uses exactly what calibrate.py saved in calibration.json,
so these are the honest numbers for the report (SRS 5.4.8: F1 >= 0.75, SRS 5.4.20: false-positive
rate <= 10%). Run it only when the model, calibration and cutoff are final: if you change
anything after seeing these results, the results stop being a fair test.

What it does:
  1. Leak check: counts test texts that also appear (exactly, or with the same first 200
     characters) in train.jsonl or validation.jsonl.
  2. Scores every test text: ai_score = 1 / (1 + exp(-(a * margin + b))), AI if >= cutoff.
  3. Prints F1, false-positive rate, recall, precision and accuracy with pass/fail on the targets,
     plus F1 on a balanced 50/50 sample (comparable to validation), results by writing type,
     and overconfidence checks: loss, calibration error (ECE) and how sure it was when wrong.
  4. Saves test_results.json, test_scores.csv and reliability_test.png to the model folder.

Refuses to run a second time (test_results.json exists) unless you pass --force.

Run from the ml folder, after prepare_data.py and calibrate.py:
    python text/evaluate_test.py --model-dir /content/drive/MyDrive/RealEye/models/<model folder>
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from analyze_errors import margins
from calibrate import calibration_bins, ece, metrics, nll, print_bins_table, save_chart, sigmoid
from mage import domain

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "text"
SEED = 42
HUMAN_LABEL = 0
AI_LABEL = 1
PREFIX_CHARS = 200  # texts sharing their first 200 characters count as near-copies
TARGET_F1, TARGET_FPR = 0.75, 0.10
CONFIDENCE_LEVELS = (0.9, 0.99)  # "how sure was it when wrong" thresholds


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace with model_dir, data_dir, force, batch_size and max_length.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir", required=True, help="Folder with the saved model and calibration.json"
    )
    parser.add_argument(
        "--data-dir", default=str(DATA_DIR), help="Folder with train/validation/test .jsonl"
    )
    parser.add_argument(
        "--force", action="store_true", help="Run again even though test results exist"
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--max-length", type=int, default=512, help="Use the same value as in training"
    )
    return parser.parse_args()


def calibrated_scores(margin_values, cal):
    """Apply the saved calibration to raw margins.

    Args:
        margin_values: Array of raw margins (AI logit - human logit).
        cal: The contents of calibration.json.

    Returns:
        Array of calibrated AI scores between 0 and 1.
    """
    # Platt scaling is current; older calibration.json files used temperature scaling.
    if cal.get("method") == "platt":
        return sigmoid(cal["a"] * margin_values + cal["b"])
    return sigmoid(margin_values / cal["temperature"])


def leak_check(test, data_dir):
    """Find test texts that also appear in train or validation (exactly, or with the same opening).

    Args:
        test: The test DataFrame (with a "text" column).
        data_dir: Folder holding train.jsonl and validation.jsonl.

    Returns:
        (exact, prefix): boolean Series over the test rows.
    """
    seen = pd.concat(
        [
            pd.read_json(Path(data_dir) / f"{name}.jsonl", lines=True)["text"]
            for name in ("train", "validation")
        ]
    )
    exact = test["text"].isin(set(seen))
    prefix = test["text"].str[:PREFIX_CHARS].isin(set(seen.str[:PREFIX_CHARS]))
    return exact, prefix


def balanced(df):
    """Take equal numbers of human and AI texts, so F1 is comparable to validation.

    Args:
        df: Rows with a "label" column.

    Returns:
        A DataFrame with the smaller class's count of each label (random, seeded).
    """
    count = int(df["label"].value_counts().min())
    return pd.concat(
        [
            df[df["label"] == label].sample(n=count, random_state=SEED)
            for label in (HUMAN_LABEL, AI_LABEL)
        ]
    )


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


def percent_or_dash(value):
    """Format a share as a percentage, or "-" when there is none.

    Args:
        value: A float, or None.

    Returns:
        For example "12.5%", or "-".
    """
    return f"{value:.1%}" if value is not None else "-"


def load_calibration(args):
    """Read calibration.json, refusing to run if it is missing or the model was already tested.

    Args:
        args: Parsed options (model_dir, force).

    Returns:
        (model_dir, cal, out_path): the model folder, the calibration and where results go.

    Raises:
        SystemExit: If calibration.json is missing, or test_results.json exists without --force.

    Side effect: prints the calibration being used.
    """
    model_dir = Path(args.model_dir)
    cal_path, out_path = model_dir / "calibration.json", model_dir / "test_results.json"
    # Calibration must come first.
    if not cal_path.exists():
        sys.exit(f"No calibration.json in {model_dir}. Run calibrate.py first.")
    # The test set is used once, unless the user insists.
    if out_path.exists() and not args.force:
        sys.exit(
            f"{out_path} already exists: this model was already tested.\n"
            "The test set should be used once. Changing anything after seeing test results makes them\n"
            "optimistic. To run again anyway (e.g. the first run crashed or used the wrong files), add --force."
        )
    cal = json.loads(cal_path.read_text())
    settings = (
        f"a = {cal['a']:.3f}, b = {cal['b']:.3f}"
        if cal.get("method") == "platt"
        else f"T = {cal['temperature']:.3f}"
    )
    print(
        f"Using {cal.get('method', 'temperature')} calibration ({settings}) and cutoff {cal['cutoff']:.4f} "
        f"from {cal_path.name}"
    )
    return model_dir, cal, out_path


def report_results(test, prefix, cal, scores, labels):
    """Print section 2: metrics at the saved cutoff, with pass/fail on the targets.

    Args:
        test: The scored test DataFrame (with "score" and "label").
        prefix: Boolean Series of possible leaks.
        cal: The calibration (for the cutoff and the validation numbers).
        scores: Calibrated scores as an array.
        labels: True labels as an array.

    Returns:
        Dict with overall, balanced, balanced_rows, f1_pass, fpr_pass and no_leak
        (None when there are no possible leaks).

    Side effect: prints to stdout.
    """
    cutoff = cal["cutoff"]
    overall = metrics(scores, labels, cutoff)
    bal = balanced(test)
    bal_metrics = metrics(bal["score"].to_numpy(), bal["label"].to_numpy(), cutoff)
    print("\n=== 2. Test results at the saved cutoff ===")
    print(f"All {len(test):,} texts:      {summary_line(overall)}")
    print(f"Balanced {len(bal):,} (50/50): {summary_line(bal_metrics)}")
    print(
        "(False-positive rate and recall don't depend on the human/AI mix; precision and F1 do.\n"
        " The balanced row is the fair comparison with validation, which was 50/50.)"
    )
    f1_pass, fpr_pass = overall["f1"] >= TARGET_F1, overall["false_positive_rate"] <= TARGET_FPR
    print(
        f"\nF1 >= {TARGET_F1} (SRS 5.4.8):                 {'PASS' if f1_pass else 'FAIL'} ({overall['f1']:.3f})"
    )
    print(
        f"False-positive rate <= {TARGET_FPR:.0%} (SRS 5.4.20):  "
        f"{'PASS' if fpr_pass else 'FAIL'} ({overall['false_positive_rate']:.1%})"
    )

    validation = cal.get("metrics_on_half_a_at_cutoff")
    # Older calibration files have no validation numbers to compare with.
    if validation:
        print(f"\nValidation (half A) for comparison: {summary_line(validation)}")

    no_leak = None
    # Re-measure without the possible leaks, if there are any.
    if prefix.any():
        kept = test[~prefix.to_numpy()]
        no_leak = metrics(kept["score"].to_numpy(), kept["label"].to_numpy(), cutoff)
        print(f"Without the {int(prefix.sum()):,} possible leaks: {summary_line(no_leak)}")
    return {
        "overall": overall,
        "balanced": bal_metrics,
        "balanced_rows": len(bal),
        "f1_pass": f1_pass,
        "fpr_pass": fpr_pass,
        "no_leak": no_leak,
    }


def report_by_type(test, cutoff):
    """Print section 3: humans flagged and AI missed, per writing type.

    Args:
        test: The scored test DataFrame (with "domain", "label" and "score").
        cutoff: The saved cutoff.

    Returns:
        Dict of writing type -> humans, humans_flagged, ai, ai_missed
        (a share is None when the type has no texts of that kind).

    Side effect: prints to stdout.
    """
    print("\n=== 3. By writing type ===")
    print(f"{'type':<9}{'humans':>8}{'flagged':>9}{'AI':>8}{'missed':>8}")
    by_type = {}
    # One row per writing type.
    for name, group in test.groupby("domain"):
        humans = group[group["label"] == HUMAN_LABEL]
        ai_texts = group[group["label"] == AI_LABEL]
        flagged = float((humans["score"] >= cutoff).mean()) if len(humans) else None
        missed = float((ai_texts["score"] < cutoff).mean()) if len(ai_texts) else None
        by_type[name] = {
            "humans": len(humans),
            "humans_flagged": flagged,
            "ai": len(ai_texts),
            "ai_missed": missed,
        }
        print(
            f"{name:<9}{len(humans):>8,}{percent_or_dash(flagged):>9}"
            f"{len(ai_texts):>8,}{percent_or_dash(missed):>8}"
        )
    return by_type


def report_overconfidence(raw_scores, scores, labels, cal):
    """Print section 4: loss, ECE and how sure the model was on its mistakes.

    Args:
        raw_scores: Uncalibrated scores as an array.
        scores: Calibrated scores as an array.
        labels: True labels as an array.
        cal: The calibration (for the cutoff and the validation numbers).

    Returns:
        Dict with ece, loss, wrong_answers and confidence_of_wrong_answers.

    Side effect: prints to stdout.
    """
    print("\n=== 4. Overconfidence and calibration on test ===")
    ece_raw, ece_cal = ece(raw_scores, labels), ece(scores, labels)
    loss_raw, loss_cal = nll(raw_scores, labels), nll(scores, labels)
    val_ece = cal.get("ece_on_half_b", {})
    val_loss = cal.get("loss_on_half_b", {})
    print(f"{'':<14}{'Loss':>8}{'ECE':>8}")
    print(f"{'Raw':<14}{loss_raw:>8.4f}{ece_raw:>8.3f}")
    print(f"{'Calibrated':<14}{loss_cal:>8.4f}{ece_cal:>8.3f}")
    # Compare with validation when calibration.json recorded it (older files used "after").
    if val_ece:
        print(
            f"Validation half B, calibrated: ECE {val_ece.get('platt', val_ece.get('after')):.3f}"
            + (
                f", loss {val_loss['platt']:.4f}"
                if "platt" in val_loss
                else " (loss 0.299 in ERROR_ANALYSIS.md)"
            )
        )
    print(
        "Loss: average penalty, much higher when the model is confidently wrong (lower is better).\n"
        "ECE: average gap between the score and how often it's AI (0 = perfectly honest)."
    )

    # Confident mistakes: how sure the model was on the texts it got wrong at the cutoff.
    wrong = (scores >= cal["cutoff"]) != (labels == AI_LABEL)
    confident = {}
    print(f"\nWrong answers at the cutoff: {int(wrong.sum()):,} of {len(labels):,}")
    # Once for the raw scores, once for the calibrated ones.
    for name, method_scores in [("raw", raw_scores), ("calibrated", scores)]:
        # Score given to the wrong answer
        sure = np.where(
            labels[wrong] == HUMAN_LABEL, method_scores[wrong], 1 - method_scores[wrong]
        )
        confident[name] = {
            f"over_{level}": float((sure > level).mean()) if wrong.any() else 0.0
            for level in CONFIDENCE_LEVELS
        }
        print(
            f"  {name:<11} score: {confident[name]['over_0.9']:>4.0%} of them over 90% sure, "
            f"{confident[name]['over_0.99']:>4.0%} over 99% sure"
        )
    print("(Oct 26 model on validation: 75% over 90%, 51% over 99%.)")
    print_bins_table({"Raw": raw_scores, "Calibrated": scores}, labels)
    return {
        "ece": {"raw": ece_raw, "calibrated": ece_cal},
        "loss": {"raw": loss_raw, "calibrated": loss_cal},
        "wrong_answers": int(wrong.sum()),
        "confidence_of_wrong_answers": confident,
    }


def report_leaks(test, data_dir):
    """Print section 1: how many test texts also appear in train or validation.

    Args:
        test: The test DataFrame (with a "text" column).
        data_dir: Folder holding train.jsonl and validation.jsonl.

    Returns:
        (exact, prefix): boolean Series over the test rows, as from leak_check().

    Side effect: prints to stdout.
    """
    exact, prefix = leak_check(test, data_dir)
    print("\n=== 1. Leak check (test texts also in train or validation) ===")
    print(
        f"Exact copies: {int(exact.sum()):,}   Same first {PREFIX_CHARS} characters: {int(prefix.sum()):,}"
    )
    # Reassure only when nothing looks copied.
    if not prefix.any():
        print("None found: the model has not seen these texts.")
    return exact, prefix


def save_scores(test, model_dir, raw_scores, scores, labels):
    """Write test_scores.csv (highest score first) and reliability_test.png.

    Args:
        test: The scored test DataFrame.
        model_dir: The model folder (a Path).
        raw_scores: Uncalibrated scores as an array.
        scores: Calibrated scores as an array.
        labels: True labels as an array.

    Side effect: writes two files to model_dir and prints where they went.
    """
    test.sort_values("score", ascending=False)[["score", "label", "domain", "src", "text"]].to_csv(
        model_dir / "test_scores.csv", index=False
    )
    save_chart(
        model_dir / "reliability_test.png",
        {
            "Raw scores": calibration_bins(raw_scores, labels),
            "Calibrated": calibration_bins(scores, labels),
        },
        "Reliability on the test set",
    )
    print(f"\nSaved test_results.json, test_scores.csv and reliability_test.png to {model_dir}")


def main():
    """Leak-check, score and report on the test set, then save the results.

    Raises:
        SystemExit: See load_calibration().

    Side effect: runs the model, prints a report and writes test_results.json,
    test_scores.csv and reliability_test.png to the model folder.
    """
    args = parse_args()
    model_dir, cal, out_path = load_calibration(args)

    test = pd.read_json(Path(args.data_dir) / "test.jsonl", lines=True)
    test["domain"] = test["src"].map(domain)
    counts = test["label"].value_counts()
    human_count, ai_count = counts.get(HUMAN_LABEL, 0), counts.get(AI_LABEL, 0)
    print(f"Test set: {len(test):,} texts (human {human_count:,} | AI {ai_count:,})")

    # 1. Leak check.
    exact, prefix = report_leaks(test, args.data_dir)

    # 2. Score.
    print()
    test["margin"] = margins(
        test["text"].tolist(), args.model_dir, args.batch_size, args.max_length
    )
    margin_values, labels = test["margin"].to_numpy(), test["label"].to_numpy()
    raw_scores, scores = sigmoid(margin_values), calibrated_scores(margin_values, cal)
    test["score"] = scores

    # 3. Results.
    results = report_results(test, prefix, cal, scores, labels)
    by_type = report_by_type(test, cal["cutoff"])
    confidence = report_overconfidence(raw_scores, scores, labels, cal)

    # 4. Save.
    record = {
        "model": model_dir.name,
        "evaluated": datetime.now().isoformat(timespec="seconds"),
        "calibration_used": {
            key: cal[key] for key in ("method", "a", "b", "temperature", "cutoff") if key in cal
        },
        "test_rows": len(test),
        "test_human": int(human_count),
        "test_ai": int(ai_count),
        "leak_check": {
            "exact_copies": int(exact.sum()),
            f"same_first_{PREFIX_CHARS}_chars": int(prefix.sum()),
        },
        "metrics": results["overall"],
        "metrics_balanced": {**results["balanced"], "rows": results["balanced_rows"]},
        "metrics_without_possible_leaks": results["no_leak"],
        "targets": {
            "f1": TARGET_F1,
            "false_positive_rate": TARGET_FPR,
            "f1_pass": results["f1_pass"],
            "fpr_pass": results["fpr_pass"],
        },
        "by_writing_type": by_type,
        **confidence,
    }
    out_path.write_text(json.dumps(record, indent=2))
    save_scores(test, model_dir, raw_scores, scores, labels)


if __name__ == "__main__":
    main()
