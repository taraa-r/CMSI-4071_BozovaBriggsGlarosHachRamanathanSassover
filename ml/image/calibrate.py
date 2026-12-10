"""Calibrate a trained image model's scores and choose its AI cutoff, using the validation set.

Same approach as text/calibrate.py, but it compares two methods and picks one with a rule set in
advance (ERROR_ANALYSIS.md, "Calibration"):
  1. Reads the saved validation logits (validation_scores.csv, from train_clip.py) and splits them
     into two halves, A and B, with the same mix of real/AI and of real sources and generators.
  2. Fits two methods on half A:
       temperature scaling  estimate = sigmoid(logit / T)       one number: stretches or squeezes
       Platt scaling        estimate = sigmoid(a * logit + b)   two numbers: stretch and shift
  3. Grades both, and the raw scores, on half B (which they never saw): ECE, log loss, Brier score.
     Decision rule: use temperature unless Platt is clearly better on half B, meaning its ECE is
     lower by more than 0.01 AND its log loss is lower. The simpler method wins ties.
  4. Chooses the cutoff on half B: the lowest one that flags at most --target-fpr of real images.
  5. Checks the cutoff on half A, which played no part in choosing it: F1, recall, false-positive
     rate, and the same broken down by real source (LAION, Pexels) and AI style.
  6. Saves calibration.json (for the server) and reliability.png to the model folder.

Both methods keep the order of the scores (an image that scored higher still scores higher), so the
choice doesn't change which images get flagged at a given false-positive rate. It changes what the
"Model estimate" shown in the extension means.

calibration.json always stores the result as Platt numbers a and b (temperature is a = 1/T, b = 0),
so the server's PlattCalibration reads either one the same way.

Only validation is used; the test set is never read. Needs no GPU and doesn't rerun CLIP.

Run from the ml folder:
    python image/calibrate.py --model-dir /content/drive/MyDrive/RealEye/models/image/<model folder>
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
REAL_LABEL, AI_LABEL = 0, 1
# Platt must beat temperature's ECE by more than this (and have lower loss) to be used.
ECE_MARGIN = 0.01

# Temperature search: a log-spaced grid, then a finer grid within +/-3% of the best value.
TEMPERATURE_MIN, TEMPERATURE_MAX = 0.05, 20
TEMPERATURE_GRID_POINTS = 400
TEMPERATURE_ZOOM = 0.03
TEMPERATURE_FINE_POINTS = 200

# Newton's method for Platt scaling.
NEWTON_MAX_STEPS = 100
NEWTON_TOLERANCE = 1e-10
HESSIAN_RIDGE = 1e-9  # keeps the 2x2 system solvable
PROBABILITY_FLOOR = 1e-12  # keeps log() finite in the loss

DEFAULT_BINS = 10  # estimate groups of 10 percentage points
BIN_WIDTH_PERCENT = 100 // DEFAULT_BINS  # width of one group, for the printed table
PLATT_SLOPE_LIMIT = 20  # a outside (0, 20) suggests bad scores
COMPARISON_TARGETS = (0.10, 0.08, 0.05)
CHART_COLORS = ["#d1495b", "#edae49", "#2e86ab"]
CHART_SIZE_INCHES = (5.5, 5.5)
CHART_DPI = 150


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace with model_dir, target_fpr and method.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir", type=Path, required=True, help="folder with validation_scores.csv"
    )
    parser.add_argument(
        "--target-fpr",
        type=float,
        default=0.08,
        help="highest share of real images allowed to be called AI (decided Nov 12: 0.08; "
        "the SRS limit is 0.10)",
    )
    parser.add_argument(
        "--method",
        choices=["auto", "temperature", "platt"],
        default="auto",
        help="auto applies the decision rule above; the others force a method",
    )
    return parser.parse_args()


# --- the math (same as text/calibrate.py) --------------------------------------------------------


def sigmoid(values):
    """Squash any number (or array) into an estimate between 0 and 1.

    Args:
        values: A number or numpy array.

    Returns:
        1 / (1 + exp(-values)), with the same shape as values.
    """
    return 1 / (1 + np.exp(-values))


def logit(probability):
    """Undo sigmoid: turn an estimate between 0 and 1 back into a logit.

    Args:
        probability: A number strictly between 0 and 1.

    Returns:
        log(probability / (1 - probability)).
    """
    return np.log(probability / (1 - probability))


def nll(estimates, labels):
    """Log loss: average penalty for the probability given to the right answer. Lower is better.

    Args:
        estimates: Array of AI estimates between 0 and 1.
        labels: Array of true labels (1 = AI, 0 = real).

    Returns:
        The mean negative log-likelihood, as a float.
    """
    estimates = np.clip(estimates, PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    return float(-np.mean(labels * np.log(estimates) + (1 - labels) * np.log(1 - estimates)))


def brier(estimates, labels):
    """Average squared gap between the estimate and the truth (0 or 1). Lower is better.

    Args:
        estimates: Array of AI estimates between 0 and 1.
        labels: Array of true labels (1 = AI, 0 = real).

    Returns:
        The Brier score, as a float.
    """
    return float(np.mean((estimates - labels) ** 2))


def fit_temperature(logits, labels):
    """Find the temperature T that makes sigmoid(logit / T) match reality best (lowest loss).

    Args:
        logits: Array of raw logits.
        labels: Array of true labels (1 = AI, 0 = real).

    Returns:
        The best T, searched from 0.05 to 20, as a float.
    """
    grid = np.exp(
        np.linspace(np.log(TEMPERATURE_MIN), np.log(TEMPERATURE_MAX), TEMPERATURE_GRID_POINTS)
    )
    best = grid[np.argmin([nll(sigmoid(logits / t), labels) for t in grid])]
    # Zoom in around the best grid point.
    fine = np.linspace(
        best * (1 - TEMPERATURE_ZOOM), best * (1 + TEMPERATURE_ZOOM), TEMPERATURE_FINE_POINTS
    )
    return float(fine[np.argmin([nll(sigmoid(logits / t), labels) for t in fine])])


def fit_platt(logits, labels):
    """Find the a and b that make sigmoid(a * logit + b) match reality best (lowest loss).

    This is a one-feature logistic regression, solved with Newton's method.

    Args:
        logits: Array of raw logits.
        labels: Array of true labels (1 = AI, 0 = real).

    Returns:
        (a, b) as floats: a stretches or squeezes the estimates, b shifts them.
    """
    features = np.column_stack([logits, np.ones_like(logits)])
    weights = np.array([1.0, 0.0])  # start from the raw scores
    step = np.full(2, np.inf)
    steps_taken = 0
    # Take Newton steps until they become tiny or the step limit is reached.
    while steps_taken < NEWTON_MAX_STEPS and not np.abs(step).max() < NEWTON_TOLERANCE:
        estimates = sigmoid(features @ weights)
        gradient = features.T @ (estimates - labels) / len(labels)
        hessian = (features.T * (estimates * (1 - estimates))) @ features / len(
            labels
        ) + HESSIAN_RIDGE * np.eye(2)
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        steps_taken += 1
    return float(weights[0]), float(weights[1])


def calibration_bins(estimates, labels, n_bins=DEFAULT_BINS):
    """Group images by estimate (0-10%, 10-20%, ...) and summarize each group.

    Args:
        estimates: Array of AI estimates between 0 and 1.
        labels: Array of true labels (1 = AI, 0 = real).
        n_bins: How many equal-width groups to use.

    Returns:
        A list of (group index, average estimate, share actually AI, number of images),
        one per non-empty group.
    """
    group = np.minimum((estimates * n_bins).astype(int), n_bins - 1)
    return [
        (
            int(index),
            float(estimates[group == index].mean()),
            float(labels[group == index].mean()),
            int((group == index).sum()),
        )
        for index in range(n_bins)
        if (group == index).any()
    ]


def ece(estimates, labels, n_bins=DEFAULT_BINS):
    """Expected calibration error: average gap between the estimate and how often it's AI.

    Weighted by group size; 0 = perfectly honest estimates.

    Args:
        estimates: Array of AI estimates between 0 and 1.
        labels: Array of true labels (1 = AI, 0 = real).
        n_bins: How many estimate groups to use.

    Returns:
        The ECE, as a float.
    """
    return sum(
        abs(average_estimate - share_ai) * count
        for _, average_estimate, share_ai, count in calibration_bins(estimates, labels, n_bins)
    ) / len(estimates)


def choose_cutoff(estimates, labels, target_fpr):
    """Find the lowest cutoff that calls at most target_fpr of real images AI.

    Args:
        estimates: Array of AI estimates (estimate >= cutoff means AI).
        labels: Array of true labels (1 = AI, 0 = real).
        target_fpr: Highest allowed share of real images called AI.

    Returns:
        The cutoff, as a float (0.0 if every real image may be flagged).
    """
    real = np.sort(estimates[labels == REAL_LABEL])[::-1]
    allowed = int(np.floor(target_fpr * len(real)))
    # Every real image may be flagged: no cutoff needed.
    if allowed >= len(real):
        return 0.0
    return float(np.nextafter(real[allowed], 1.0))


def metrics(estimates, labels, cutoff):
    """Measure how well "estimate >= cutoff means AI" does.

    Args:
        estimates: Array of AI estimates.
        labels: Array of true labels (1 = AI, 0 = real).
        cutoff: The estimate at or above which an image is called AI.

    Returns:
        Dict with f1, precision, recall, false_positive_rate and accuracy
        (each 0.0 when its denominator is zero).
    """
    predicted_ai = estimates >= cutoff
    true_pos = int((predicted_ai & (labels == AI_LABEL)).sum())
    false_pos = int((predicted_ai & (labels == REAL_LABEL)).sum())
    false_neg = int((~predicted_ai & (labels == AI_LABEL)).sum())
    true_neg = int((~predicted_ai & (labels == REAL_LABEL)).sum())
    precision = true_pos / (true_pos + false_pos) if true_pos + false_pos else 0.0
    recall = true_pos / (true_pos + false_neg) if true_pos + false_neg else 0.0
    return {
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": false_pos / (false_pos + true_neg) if false_pos + true_neg else 0.0,
        "accuracy": (true_pos + true_neg) / len(labels),
    }


# --- output ------------------------------------------------------------------------------------------


def print_bins_table(columns, labels):
    """Print a side-by-side table: for each estimate group, the share actually AI and the count.

    Args:
        columns: Dict of column name -> array of AI estimates.
        labels: Array of true labels (1 = AI, 0 = real).

    Side effect: prints to stdout.
    """
    tables = [
        {index: (share_ai, count) for index, _, share_ai, count in calibration_bins(values, labels)}
        for values in columns.values()
    ]
    print(f"\n{'Estimate':<12}" + "".join(f"{name + ': AI (images)':>28}" for name in columns))
    # One row per estimate group; "-" where a column has no images in that group.
    for index in range(DEFAULT_BINS):
        cells = [
            f"{table[index][0]:>6.0%} ({table[index][1]:>4})" if index in table else "-"
            for table in tables
        ]
        low = index * BIN_WIDTH_PERCENT
        print(
            f"  {low:>3}-{low + BIN_WIDTH_PERCENT:<3}%  " + "".join(f"{cell:>28}" for cell in cells)
        )


def save_chart(path, curves, title):
    """Save a reliability chart: average estimate vs share actually AI, one line per curve.

    Args:
        path: Where to write the PNG.
        curves: Dict of label -> calibration_bins() output.
        title: Chart title.

    Side effect: writes the PNG, or prints a note and does nothing if matplotlib is missing.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed, skipping reliability.png)")
        return
    fig, ax = plt.subplots(figsize=CHART_SIZE_INCHES)
    ax.plot(
        [0, 1],
        [0, 1],
        color="#999",
        linestyle="--",
        linewidth=1,
        label="Perfectly honest estimates",
    )
    # One line per calibration method.
    for (label, bins), color in zip(curves.items(), CHART_COLORS):
        ax.plot(
            [group[1] for group in bins],
            [group[2] for group in bins],
            marker="o",
            color=color,
            label=label,
        )
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Model estimate (average in each group)",
        ylabel="Share of those images that are actually AI",
        title=title,
    )
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=CHART_DPI)
    plt.close(fig)


# --- the steps -------------------------------------------------------------------------------------


def load_halves(args):
    """Read validation_scores.csv and split it into halves A and B.

    Both halves have the same mix of real/AI and of sources/generators ("model" is the real
    source for real images and the generator for AI images).

    Args:
        args: The command-line options (model_dir).

    Returns:
        (df, half_a, half_b): all validation rows and the two halves.

    Raises:
        SystemExit: If validation_scores.csv is missing.

    Side effect: prints the sizes.
    """
    path = args.model_dir / "validation_scores.csv"
    # The scores come from training.
    if not path.exists():
        raise SystemExit(f"{path} not found. Train the model with train_clip.py first.")
    # Columns: row_id, label (1 = AI), model (real source or generator), style, kb, logit, score
    df = pd.read_csv(path)
    df["label"] = df["label"].astype(int)
    half_a = df.groupby(["label", "model"], group_keys=False).sample(frac=0.5, random_state=SEED)
    half_b = df.drop(half_a.index)
    print(
        f"Validation: {len(df):,} images ({(df.label == REAL_LABEL).sum():,} real, "
        f"{(df.label == AI_LABEL).sum():,} AI)"
    )
    print(f"Half A: {len(half_a):,} (fit calibration, then check the cutoff)")
    print(f"Half B: {len(half_b):,} (grade calibration, choose the cutoff)")
    return df, half_a, half_b


def fit_and_grade(m_a, y_a, m_b, y_b):
    """Step 1: fit temperature and Platt scaling on half A and grade them on half B.

    Args:
        m_a, y_a: Half A's logits and labels.
        m_b, y_b: Half B's logits and labels.

    Returns:
        (temperature, a_platt, b_platt, est_b, scores): the fitted values, half B's estimates
        per method ("Raw", "Temperature", "Platt"), and each method's ece, log_loss and brier.

    Side effect: prints the fitted values, grades and the estimate-group table.
    """
    temperature = fit_temperature(m_a, y_a)
    a_platt, b_platt = fit_platt(m_a, y_a)
    est_b = {
        "Raw": sigmoid(m_b),
        "Temperature": sigmoid(m_b / temperature),
        "Platt": sigmoid(a_platt * m_b + b_platt),
    }
    scores = {
        name: {"ece": ece(values, y_b), "log_loss": nll(values, y_b), "brier": brier(values, y_b)}
        for name, values in est_b.items()
    }

    print("\n=== 1. Calibration (fitted on half A, graded on half B) ===")
    print(
        f"Temperature scaling: T = {temperature:.3f}  (T > 1 squeezes over-confident scores toward 50%)"
    )
    print(
        f"Platt scaling:       a = {a_platt:.3f} (stretch), b = {b_platt:.3f} (shift; < 0 toward real, > 0 toward AI)"
    )
    # A very small, negative or huge a usually means the scores are broken.
    if not 0 < a_platt < PLATT_SLOPE_LIMIT:
        print(
            "WARNING: Platt's a is outside the expected range (0-20). Check validation_scores.csv."
        )
    print(f"\n{'':<14}{'ECE':>8}{'Log loss':>11}{'Brier':>9}")
    # One row per method.
    for name, grade in scores.items():
        print(f"{name:<14}{grade['ece']:>8.3f}{grade['log_loss']:>11.4f}{grade['brier']:>9.4f}")
    print(
        "ECE = average gap between the estimate and how often it's AI (0 = perfectly honest). "
        "Lower is better for all three."
    )
    print_bins_table(est_b, y_b)
    return temperature, a_platt, b_platt, est_b, scores


def choose_method(requested: str, scores: dict) -> tuple[str, str]:
    """Apply the decision rule: temperature unless Platt is clearly better on half B.

    Args:
        requested: --method: "auto", "temperature" or "platt".
        scores: Each method's grades from fit_and_grade().

    Returns:
        (method, why): "temperature" or "platt", and the reason in words.
    """
    temp, platt = scores["Temperature"], scores["Platt"]
    platt_clearly_better = (temp["ece"] - platt["ece"] > ECE_MARGIN) and (
        platt["log_loss"] < temp["log_loss"]
    )
    # A forced method skips the rule.
    if requested == "auto":
        method = "platt" if platt_clearly_better else "temperature"
        why = (
            f"Platt's ECE is lower by {temp['ece'] - platt['ece']:.3f} (> {ECE_MARGIN}) and its log loss is lower"
            if platt_clearly_better
            else f"Platt is not clearly better (ECE difference {temp['ece'] - platt['ece']:+.3f}, "
            f"needs > {ECE_MARGIN}, "
            f"and lower log loss), so the simpler method is used"
        )
    else:
        method, why = requested, "chosen with --method"
    return method, why


def check_on_half_a(half_a, y_a, p_a, p_b, y_b, cutoff):
    """Step 3: measure the cutoff on half A, overall, by real source and by AI style.

    Args:
        half_a: Half A's rows (for model and style).
        y_a: Half A's labels.
        p_a: Half A's calibrated estimates.
        p_b, y_b: Half B's calibrated estimates and labels (for the comparison targets).
        cutoff: The chosen cutoff.

    Returns:
        (check, by_source, by_style, others): metrics at the cutoff, false-positive rate and
        average estimate per real source, recall per AI style, and results for other targets.

    Side effect: prints to stdout.
    """
    check = metrics(p_a, y_a, cutoff)
    print("\n=== 3. Check on half A (not used to choose the cutoff) ===")
    print(
        f"F1 {check['f1']:.3f} | false-positive rate {check['false_positive_rate']:.1%} | "
        f"recall {check['recall']:.1%} | precision {check['precision']:.1%} | accuracy {check['accuracy']:.1%}"
    )
    print("Targets: F1 >= 0.75 and false-positive rate <= 10% (SRS 5.4.9, 5.4.21)")

    flagged = p_a >= cutoff
    real_a = half_a.assign(flagged=flagged, estimate=p_a)[y_a == REAL_LABEL]
    ai_a = half_a.assign(flagged=flagged, estimate=p_a)[y_a == AI_LABEL]
    print("\nReal images flagged as AI on half A, by source (and their average estimate):")
    by_source = {}
    # One line per real source.
    for name, group in real_a.groupby("model"):
        by_source[name] = {
            "false_positive_rate": float(group.flagged.mean()),
            "average_estimate": float(group.estimate.mean()),
        }
        print(
            f"  {name:<8} {group.flagged.mean():>6.1%}  ({int(group.flagged.sum())} of {len(group)})   "
            f"average estimate {group.estimate.mean():.2f}"
        )
    print("AI images caught on half A, by style:")
    by_style = {}
    # One line per AI style.
    for name, group in ai_a.groupby("style"):
        by_style[name] = float(group.flagged.mean())
        print(
            f"  {name:<13} {group.flagged.mean():>6.1%}  ({int(group.flagged.sum())} of {len(group)})"
        )

    print("\nOther targets, for comparison (cutoff chosen on B, checked on A):")
    others = {}
    # Try each comparison target the same way as the real one.
    for target in COMPARISON_TARGETS:
        target_cutoff = choose_cutoff(p_b, y_b, target)
        result = metrics(p_a, y_a, target_cutoff)
        others[f"{target:.2f}"] = {"cutoff": target_cutoff, **result}
        print(
            f"  target {target:>4.0%}: cutoff {target_cutoff:.4f} -> F1 {result['f1']:.3f}, "
            f"false positives {result['false_positive_rate']:.1%}, recall {result['recall']:.1%}"
        )
    return check, by_source, by_style, others


def save_results(args, row_count, fit, choice, cutoffs, half_a_results, y_b) -> None:
    """Step 4: write calibration.json and reliability.png to the model folder.

    Args:
        args: The command-line options (model_dir, target_fpr).
        row_count: Number of validation rows.
        fit: (temperature, a_platt, b_platt, est_b, scores) from fit_and_grade().
        choice: (method, why, a, b): the chosen method, its reason, and its Platt numbers.
        cutoffs: (cutoff, raw_cutoff): the calibrated cutoff and its raw-score equivalent.
        half_a_results: (check, by_source, by_style, others) from check_on_half_a().
        y_b: Half B's labels.

    Side effect: writes two files and prints where they went.
    """
    temperature, a_platt, b_platt, est_b, scores = fit
    method, why, a, b = choice
    cutoff, raw_cutoff = cutoffs
    check, by_source, by_style, others = half_a_results
    record = {
        "model": args.model_dir.name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "method": "platt",
        "fitted_method": method,
        "a": a,
        "b": b,
        "cutoff": cutoff,
        "target_false_positive_rate": args.target_fpr,
        "how_to_use": "logit = head output; estimate = 1 / (1 + exp(-(a * logit + b))); label AI if estimate >= cutoff",
        "note": (
            "temperature scaling, stored as Platt with a = 1/T and b = 0"
            if method == "temperature"
            else "Platt scaling"
        ),
        "decision_rule": (
            "temperature unless Platt's ECE on half B is lower by more than "
            f"{ECE_MARGIN} and its log loss is lower"
        ),
        "decision": why,
        "temperature": {"T": temperature},
        "platt": {"a": a_platt, "b": b_platt},
        "raw_score_equivalent_of_cutoff": raw_cutoff,
        "validation_rows": row_count,
        "split": "validation halved by label and source/generator (seed 42): calibration fit on A, cutoff chosen on B",
        "on_half_b": scores,
        "metrics_on_half_a_at_cutoff": check,
        "half_a_false_positives_by_source": by_source,
        "half_a_recall_by_style": by_style,
        "other_targets_on_half_a": others,
    }
    (args.model_dir / "calibration.json").write_text(json.dumps(record, indent=2))
    save_chart(
        args.model_dir / "reliability.png",
        {
            "Raw scores": calibration_bins(est_b["Raw"], y_b),
            f"Temperature (T = {temperature:.2f})": calibration_bins(est_b["Temperature"], y_b),
            f"Platt (a = {a_platt:.2f}, b = {b_platt:.2f})": calibration_bins(est_b["Platt"], y_b),
        },
        "Image model: reliability on validation half B",
    )
    print(f"\nSaved {args.model_dir / 'calibration.json'} and reliability.png")
    print("Next: the one-time test set evaluation with this calibration and cutoff.")


def main():
    """Calibrate, choose the cutoff, check it, and save calibration.json and reliability.png.

    Raises:
        SystemExit: If validation_scores.csv is missing.

    Side effect: prints a report and writes two files to the model folder.
    """
    args = parse_args()
    df, half_a, half_b = load_halves(args)
    m_a, y_a = half_a["logit"].to_numpy(), half_a["label"].to_numpy()
    m_b, y_b = half_b["logit"].to_numpy(), half_b["label"].to_numpy()

    # 1. Fit both methods on A, grade on B.
    temperature, a_platt, b_platt, est_b, scores = fit_and_grade(m_a, y_a, m_b, y_b)
    method, why = choose_method(args.method, scores)
    a, b = (a_platt, b_platt) if method == "platt" else (1 / temperature, 0.0)
    print(f"\nChosen: {method} ({why}).")
    print(f"Saved as Platt numbers: a = {a:.4f}, b = {b:.4f}")

    # 2. Cutoff, chosen on B with the chosen method.
    p_b, p_a = sigmoid(a * m_b + b), sigmoid(a * m_a + b)
    cutoff = choose_cutoff(p_b, y_b, args.target_fpr)
    raw_cutoff = float(sigmoid((logit(cutoff) - b) / a)) if 0 < cutoff < 1 else cutoff
    print(f"\n=== 2. Cutoff for <= {args.target_fpr:.0%} false positives (chosen on half B) ===")
    print(
        f"Calibrated cutoff: {cutoff:.4f}   (same as raw score {raw_cutoff:.4f} before calibration)"
    )

    # 3. Check on A.
    check, by_source, by_style, others = check_on_half_a(half_a, y_a, p_a, p_b, y_b, cutoff)

    # 4. Save.
    save_results(
        args,
        len(df),
        (temperature, a_platt, b_platt, est_b, scores),
        (method, why, a, b),
        (cutoff, raw_cutoff),
        (check, by_source, by_style, others),
        y_b,
    )


if __name__ == "__main__":
    main()
