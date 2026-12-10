"""Calibrate a trained text model's scores and choose its AI cutoff, using the validation set.

What it does (see ERROR_ANALYSIS.md for the reasoning):
  1. Scores every validation text and splits them into two halves, A and B
     (same mix of human/AI and writing types in each).
  2. Platt scaling: finds two numbers, a and b, so that scores mean what they say
     ("80% AI" is right about 80% of the time). Fitted on half A.
     ai_score = 1 / (1 + exp(-(a * margin + b))), where margin = AI logit - human logit.
     a stretches or squeezes the scores; b shifts them toward AI or human.
     Temperature scaling (a alone, b = 0) is also fitted, only for comparison.
  3. Chooses the cutoff on half B: the lowest one that keeps false positives
     (human texts called AI) at or below --target-fpr.
  4. Checks each step on the half it did NOT use, so no number is graded on its own answers:
     calibration error is measured on B; F1 and false-positive rate at the cutoff on A.
  5. Saves calibration.json (a, b and cutoff, for the server) and reliability.png (chart) to the model folder.

Calibration never changes which text scores higher than which (as long as a > 0), so it can't
change F1 or the false-positive rate. It changes the numbers: the percentage shown in the
extension becomes honest.

Run from the ml folder, after prepare_data.py:
    python text/calibrate.py --model-dir /content/drive/MyDrive/RealEye/models/<model folder>
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from analyze_errors import margins
from mage import domain

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "text"
SEED = 42
HUMAN_LABEL = 0
AI_LABEL = 1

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

DEFAULT_BINS = 10  # score groups of 10 percentage points
BIN_WIDTH_PERCENT = 100 // DEFAULT_BINS  # width of one group, for the printed table
PLATT_SLOPE_LIMIT = 20  # a outside (0, 20) suggests the model scored badly
COMPARISON_TARGETS = (0.10, 0.07, 0.05, 0.03)
CHART_COLORS = ["#d1495b", "#edae49", "#2e86ab"]
CHART_SIZE_INCHES = (5.5, 5.5)
CHART_DPI = 150


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace with model_dir, data, target_fpr, batch_size, max_length and limit.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir", required=True, help="Folder with the saved model (from train_text.py)"
    )
    parser.add_argument("--data", default=str(DATA_DIR / "validation.jsonl"))
    parser.add_argument(
        "--target-fpr",
        type=float,
        default=0.05,
        help="Highest share of human texts allowed to be called AI (SRS limit is 0.10; "
        "aiming lower leaves room for the test set to come out worse)",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--max-length", type=int, default=512, help="Use the same value as in training"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Only use this many rows (for quick tests)"
    )
    return parser.parse_args()


def sigmoid(values):
    """Squash any number (or array) into a score between 0 and 1.

    Args:
        values: A number or numpy array.

    Returns:
        1 / (1 + exp(-values)), with the same shape as values.
    """
    return 1 / (1 + np.exp(-values))


def logit(probability):
    """Undo sigmoid: turn a score between 0 and 1 back into a margin.

    Args:
        probability: A number strictly between 0 and 1.

    Returns:
        log(probability / (1 - probability)).
    """
    return np.log(probability / (1 - probability))


def nll(scores, labels):
    """Average penalty (cross-entropy) for the scores. Lower is better.

    Args:
        scores: Array of AI scores between 0 and 1.
        labels: Array of true labels (1 = AI, 0 = human).

    Returns:
        The mean negative log-likelihood, as a float.
    """
    scores = np.clip(scores, PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    return float(-np.mean(labels * np.log(scores) + (1 - labels) * np.log(1 - scores)))


def fit_temperature(margin_values, labels):
    """Find the temperature T that makes sigmoid(margin / T) match reality best (lowest loss).

    Args:
        margin_values: Array of raw margins (AI logit - human logit).
        labels: Array of true labels (1 = AI, 0 = human).

    Returns:
        The best T, searched from 0.05 to 20, as a float.
    """
    grid = np.exp(
        np.linspace(np.log(TEMPERATURE_MIN), np.log(TEMPERATURE_MAX), TEMPERATURE_GRID_POINTS)
    )
    best = grid[np.argmin([nll(sigmoid(margin_values / t), labels) for t in grid])]
    # Zoom in around the best grid point.
    fine = np.linspace(
        best * (1 - TEMPERATURE_ZOOM), best * (1 + TEMPERATURE_ZOOM), TEMPERATURE_FINE_POINTS
    )
    return float(fine[np.argmin([nll(sigmoid(margin_values / t), labels) for t in fine])])


def fit_platt(margin_values, labels):
    """Find the a and b that make sigmoid(a * margin + b) match reality best (lowest loss).

    This is a one-feature logistic regression, solved with Newton's method.

    Args:
        margin_values: Array of raw margins (AI logit - human logit).
        labels: Array of true labels (1 = AI, 0 = human).

    Returns:
        (a, b) as floats: a stretches or squeezes the scores, b shifts them.
    """
    features = np.column_stack([margin_values, np.ones_like(margin_values)])
    weights = np.array([1.0, 0.0])  # start from the raw scores
    step = np.full(2, np.inf)
    steps_taken = 0
    # Take Newton steps until they become tiny or the step limit is reached.
    while steps_taken < NEWTON_MAX_STEPS and not np.abs(step).max() < NEWTON_TOLERANCE:
        scores = sigmoid(features @ weights)
        gradient = features.T @ (scores - labels) / len(labels)
        hessian = (features.T * (scores * (1 - scores))) @ features / len(
            labels
        ) + HESSIAN_RIDGE * np.eye(2)
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        steps_taken += 1
    return float(weights[0]), float(weights[1])


def calibration_bins(scores, labels, n_bins=DEFAULT_BINS):
    """Group texts by AI score (0-10%, 10-20%, ...) and summarize each group.

    Args:
        scores: Array of AI scores between 0 and 1.
        labels: Array of true labels (1 = AI, 0 = human).
        n_bins: How many equal-width groups to use.

    Returns:
        A list of (group index, average score, share actually AI, number of texts),
        one per non-empty group.
    """
    group = np.minimum((scores * n_bins).astype(int), n_bins - 1)
    return [
        (
            int(index),
            float(scores[group == index].mean()),
            float(labels[group == index].mean()),
            int((group == index).sum()),
        )
        for index in range(n_bins)
        if (group == index).any()
    ]


def ece(scores, labels, n_bins=DEFAULT_BINS):
    """Expected calibration error: the average gap between score and how often it's AI.

    The gap is weighted by group size. 0 = perfectly honest scores;
    0.15 = scores are off by 15 percentage points on average.

    Args:
        scores: Array of AI scores between 0 and 1.
        labels: Array of true labels (1 = AI, 0 = human).
        n_bins: How many score groups to use.

    Returns:
        The ECE, as a float.
    """
    return sum(
        abs(average_score - share_ai) * count
        for _, average_score, share_ai, count in calibration_bins(scores, labels, n_bins)
    ) / len(scores)


def choose_cutoff(scores, labels, target_fpr):
    """Find the lowest cutoff that calls at most target_fpr of human texts AI.

    Args:
        scores: Array of AI scores (score >= cutoff means AI).
        labels: Array of true labels (1 = AI, 0 = human).
        target_fpr: Highest allowed share of human texts called AI.

    Returns:
        The cutoff, as a float (0.0 if every human text may be flagged).
    """
    human = np.sort(scores[labels == HUMAN_LABEL])[::-1]  # highest first
    allowed = int(np.floor(target_fpr * len(human)))  # how many humans may be flagged
    # Every human may be flagged: no cutoff needed.
    if allowed >= len(human):
        return 0.0
    # Just above the first human that must not be flagged
    return float(np.nextafter(human[allowed], 1.0))


def metrics(scores, labels, cutoff):
    """Measure how well "score >= cutoff means AI" does.

    Args:
        scores: Array of AI scores.
        labels: Array of true labels (1 = AI, 0 = human).
        cutoff: The score at or above which a text is called AI.

    Returns:
        Dict with f1, precision, recall, false_positive_rate and accuracy
        (each 0.0 when its denominator is zero).
    """
    predicted_ai = scores >= cutoff
    true_pos = int((predicted_ai & (labels == AI_LABEL)).sum())
    false_pos = int((predicted_ai & (labels == HUMAN_LABEL)).sum())
    false_neg = int((~predicted_ai & (labels == AI_LABEL)).sum())
    true_neg = int((~predicted_ai & (labels == HUMAN_LABEL)).sum())
    precision = true_pos / (true_pos + false_pos) if true_pos + false_pos else 0.0
    recall = true_pos / (true_pos + false_neg) if true_pos + false_neg else 0.0
    return {
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": false_pos / (false_pos + true_neg) if false_pos + true_neg else 0.0,
        "accuracy": (true_pos + true_neg) / len(labels),
    }


def print_bins_table(columns, labels):
    """Print a side-by-side table: for each score group, the share actually AI and the count.

    Args:
        columns: Dict of column name -> array of AI scores.
        labels: Array of true labels (1 = AI, 0 = human).

    Side effect: prints to stdout.
    """
    tables = [
        {index: (share_ai, count) for index, _, share_ai, count in calibration_bins(scores, labels)}
        for scores in columns.values()
    ]
    print(f"\n{'Score group':<12}" + "".join(f"{name + ': AI (texts)':>26}" for name in columns))
    # One row per score group; "-" where a column has no texts in that group.
    for index in range(DEFAULT_BINS):
        cells = [
            f"{table[index][0]:>6.0%} ({table[index][1]:>4})" if index in table else "-"
            for table in tables
        ]
        low = index * BIN_WIDTH_PERCENT
        print(
            f"  {low:>3}-{low + BIN_WIDTH_PERCENT:<3}%  " + "".join(f"{cell:>26}" for cell in cells)
        )


def save_chart(path, curves, title):
    """Save a reliability chart: average score vs share actually AI, one line per curve.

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
        [0, 1], [0, 1], color="#999", linestyle="--", linewidth=1, label="Perfectly honest scores"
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
        xlabel="Model's AI score (average in each group)",
        ylabel="Share of those texts that are actually AI",
        title=title,
    )
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=CHART_DPI)
    plt.close(fig)


def load_scored_halves(args):
    """Read the validation data, score it, and split it into halves A and B.

    Both halves have the same mix of human/AI and writing types.

    Args:
        args: Parsed options (data, limit, model_dir, batch_size, max_length).

    Returns:
        (df, half_a, half_b): the whole scored DataFrame and its two halves.
    """
    df = pd.read_json(args.data, lines=True)
    # Quick test runs use a random sample.
    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=SEED)
    df["domain"] = df["src"].map(domain)
    df["margin"] = margins(df["text"].tolist(), args.model_dir, args.batch_size, args.max_length)
    half_a = df.groupby(["label", "domain"], group_keys=False).sample(frac=0.5, random_state=SEED)
    half_b = df.drop(half_a.index)
    print(f"\nHalf A: {len(half_a):,} texts (fit calibration, then check the cutoff)")
    print(f"Half B: {len(half_b):,} texts (choose the cutoff, check calibration)")
    return df, half_a, half_b


def calibrate(m_a, y_a, m_b, y_b):
    """Step 1: fit Platt (and temperature, for comparison) on A and report on B.

    Args:
        m_a, y_a: Margins and labels of half A.
        m_b, y_b: Margins and labels of half B.

    Returns:
        (temperature, a, b, scores_b), where scores_b maps "raw", "temperature"
        and "platt" to half B's scores under each method.

    Side effect: prints the fitted values, ECE/loss and the score-group table.
    """
    temperature = fit_temperature(m_a, y_a)
    a, b = fit_platt(m_a, y_a)
    scores_b = {
        "raw": sigmoid(m_b),
        "temperature": sigmoid(m_b / temperature),
        "platt": sigmoid(a * m_b + b),
    }
    print("\n=== 1. Calibration (fitted on half A, measured on half B) ===")
    print(
        f"Platt scaling: a = {a:.3f} (stretch; < 1 squeezes, > 1 spreads), "
        f"b = {b:.3f} (shift; < 0 toward human, > 0 toward AI)"
    )
    # A very small, negative or huge a usually means the model scored the texts badly.
    if not 0 < a < PLATT_SLOPE_LIMIT:
        print(
            "WARNING: a is outside the expected range (0-20). Check the model scored the texts properly "
            "(e.g. that every text didn't get nearly the same score)."
        )
    print(f"Temperature scaling, for comparison: T = {temperature:.3f}")
    print(f"\n{'':<22}{'ECE':>8}{'Loss':>10}")
    names = [("Raw scores", "raw"), ("Temperature", "temperature"), ("Platt (used)", "platt")]
    # One row per method.
    for name, key in names:
        print(f"{name:<22}{ece(scores_b[key], y_b):>8.3f}{nll(scores_b[key], y_b):>10.4f}")
    print("ECE = average gap between the score and how often it's AI (0 = perfectly honest).")
    print_bins_table(
        {
            "Raw": scores_b["raw"],
            "Temperature": scores_b["temperature"],
            "Platt": scores_b["platt"],
        },
        y_b,
    )
    return temperature, a, b, scores_b


def check_on_half_a(half_a, platt_a, y_a, platt_b, y_b, cutoff):
    """Step 3: measure the cutoff on half A, which played no part in choosing it.

    Args:
        half_a: Half A's rows (for the writing types).
        platt_a, y_a: Half A's calibrated scores and labels.
        platt_b, y_b: Half B's calibrated scores and labels (for the comparison targets).
        cutoff: The chosen cutoff.

    Returns:
        The metrics() dict for half A at the cutoff.

    Side effect: prints the results, per writing type and for other targets.
    """
    check = metrics(platt_a, y_a, cutoff)
    print("\n=== 3. Check on half A (not used to choose the cutoff) ===")
    print(
        f"F1 {check['f1']:.3f} | false-positive rate {check['false_positive_rate']:.1%} | "
        f"recall {check['recall']:.1%} | precision {check['precision']:.1%} | accuracy {check['accuracy']:.1%}"
    )
    print("Targets: F1 >= 0.75 and false-positive rate <= 10% (SRS 5.4.8, 5.4.20)")

    print("\nHumans flagged as AI on half A, by writing type:")
    flagged = (platt_a >= cutoff) & (y_a == HUMAN_LABEL)
    by_type = pd.DataFrame(
        {"domain": half_a["domain"].to_numpy(), "human": y_a == HUMAN_LABEL, "flagged": flagged}
    )
    # One line per writing type, humans only.
    for name, group in by_type[by_type["human"]].groupby("domain"):
        print(
            f"  {name:<8} {group['flagged'].mean():>5.0%}  ({group['flagged'].sum()} of {len(group)})"
        )

    print("\nOther targets, for comparison (cutoff chosen on B, checked on A):")
    # Try each comparison target the same way as the real one.
    for target in COMPARISON_TARGETS:
        target_cutoff = choose_cutoff(platt_b, y_b, target)
        result = metrics(platt_a, y_a, target_cutoff)
        print(
            f"  target {target:>4.0%}: cutoff {target_cutoff:.4f} -> F1 {result['f1']:.3f}, "
            f"false positives {result['false_positive_rate']:.1%}, recall {result['recall']:.1%}"
        )
    return check


def save_results(args, row_count, fit, cutoff, raw_cutoff, check, y_b):
    """Step 4: write calibration.json and reliability.png to the model folder.

    Args:
        args: Parsed options (model_dir, target_fpr).
        row_count: Number of validation rows used.
        fit: (temperature, a, b, scores_b) from calibrate().
        cutoff: The chosen calibrated cutoff.
        raw_cutoff: The same cutoff on the raw score scale.
        check: Half A's metrics at the cutoff.
        y_b: Half B's labels.

    Side effect: writes two files and prints where they went.
    """
    temperature, a, b, scores_b = fit
    model_dir = Path(args.model_dir)
    record = {
        "model": model_dir.name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "method": "platt",
        "a": a,
        "b": b,
        "cutoff": cutoff,
        "target_false_positive_rate": args.target_fpr,
        "how_to_use": "margin = logit[1] - logit[0]; ai_score = 1 / (1 + exp(-(a * margin + b))); "
        "label AI if ai_score >= cutoff",
        "raw_score_equivalent_of_cutoff": raw_cutoff,
        "temperature_for_comparison": temperature,
        "validation_rows": row_count,
        "split": "validation halved by label and writing type (seed 42): calibration fit on A, cutoff chosen on B",
        "ece_on_half_b": {key: ece(scores, y_b) for key, scores in scores_b.items()},
        "loss_on_half_b": {key: nll(scores, y_b) for key, scores in scores_b.items()},
        "metrics_on_half_a_at_cutoff": check,
    }
    (model_dir / "calibration.json").write_text(json.dumps(record, indent=2))
    save_chart(
        model_dir / "reliability.png",
        {
            "Raw scores": calibration_bins(scores_b["raw"], y_b),
            f"Temperature (T = {temperature:.2f})": calibration_bins(scores_b["temperature"], y_b),
            f"Platt (a = {a:.2f}, b = {b:.2f})": calibration_bins(scores_b["platt"], y_b),
        },
        "Reliability on validation half B",
    )
    print(f"\nSaved {model_dir / 'calibration.json'} and reliability.png")
    print("Next: one final run on the test set with this calibration and cutoff.")


def main():
    """Calibrate, choose the cutoff, check it, and save the results.

    Side effect: runs the model, prints a report and writes two files to the model folder.
    """
    args = parse_args()
    df, half_a, half_b = load_scored_halves(args)
    m_a, y_a = half_a["margin"].to_numpy(), half_a["label"].to_numpy()
    m_b, y_b = half_b["margin"].to_numpy(), half_b["label"].to_numpy()

    # 1. Calibration, fitted on A. Platt is used; temperature is shown for comparison.
    fit = calibrate(m_a, y_a, m_b, y_b)
    _, a, b, scores_b = fit

    # 2. Cutoff, chosen on B (Platt scores).
    cutoff = choose_cutoff(scores_b["platt"], y_b, args.target_fpr)
    raw_cutoff = float(sigmoid((logit(cutoff) - b) / a)) if 0 < cutoff < 1 else cutoff
    print(f"\n=== 2. Cutoff for <= {args.target_fpr:.0%} false positives (chosen on half B) ===")
    print(
        f"Calibrated cutoff: {cutoff:.4f}   (same as raw score {raw_cutoff:.4f} before calibration)"
    )

    # 3. Check the cutoff on A, which played no part in choosing it.
    platt_a = sigmoid(a * m_a + b)
    check = check_on_half_a(half_a, platt_a, y_a, scores_b["platt"], y_b, cutoff)

    # 4. Save.
    save_results(args, len(df), fit, cutoff, raw_cutoff, check, y_b)


if __name__ == "__main__":
    main()
