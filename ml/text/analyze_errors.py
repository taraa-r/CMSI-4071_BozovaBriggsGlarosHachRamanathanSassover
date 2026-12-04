"""Look at what a trained text model gets wrong on the validation set.

Answers three questions:
  1. Which kinds of human writing get flagged as AI? (grouped by MAGE source, e.g. yelp, xsum)
  2. How confident is the model when it is wrong?
  3. Did validation loss go up between epochs? (only if trainer_state.json was kept)

Run from the ml folder, after prepare_data.py:
    python text/analyze_errors.py --model-dir /content/drive/MyDrive/RealEye/models/distilroberta-base-20261026-2310

Prints the tables and saves every validation score to <model dir>/validation_scores.csv,
so you can sort and read the mistakes yourself (e.g. in Google Sheets).
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from mage import AI_LABEL, HUMAN_LABEL, domain
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "text"

SEED = 42
PROGRESS_EVERY_BATCHES = 20  # print progress after this many batches
TOP_FLAGGED_COUNT = 10  # human texts listed as "most AI-like"
PREVIEW_CHARS = 150  # characters of each listed text
# Confidence levels reported for wrong answers.
CONFIDENCE_LEVELS = (0.9, 0.99, 0.999)


def parse_args():
    """Read the command-line options.

    Returns:
        The options (see --help).
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir", required=True, help="Folder with the saved model (from train_text.py)"
    )
    parser.add_argument("--data", default=str(DATA_DIR / "validation.jsonl"))
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.5, 0.999],
        help="Cutoffs to compare (score >= cutoff means 'AI')",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--max-length", type=int, default=512, help="Use the same value as in training"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Only score this many rows (for quick tests)"
    )
    return parser.parse_args()


def margins(texts, model_dir, batch_size, max_length):
    """The model's raw output for each text: AI logit minus human logit.

    Positive leans AI, negative leans human. The AI score is sigmoid(margin), which equals
    the softmax probability of label 1. calibrate.py divides this by a temperature first.

    Side effect: prints progress.

    Args:
        texts: The texts to score.
        model_dir: The trained model's folder.
        batch_size: Texts scored at once.
        max_length: Tokens read per text; use the value from training.

    Returns:
        One margin per text, in the same order.
    """
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    print(f"Scoring {len(texts):,} texts on {device}...")

    out = []
    # Score one batch at a time.
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(
            texts[start : start + batch_size],
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=device == "cuda"):
            logits = model(**batch).logits.float()
        out += (logits[:, AI_LABEL] - logits[:, HUMAN_LABEL]).tolist()
        # Report progress now and then.
        if (start // batch_size) % PROGRESS_EVERY_BATCHES == 0:
            print(f"  {start + len(batch['input_ids']):,} / {len(texts):,}")
    return out


def pick_device():
    """Choose where to run the model.

    Returns:
        "cuda" (NVIDIA GPU), "mps" (Apple GPU) or "cpu".
    """
    # Prefer an NVIDIA GPU, then an Apple GPU.
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def score(texts, model_dir, batch_size, max_length):
    """Score texts with the uncalibrated model.

    Args:
        texts: The texts.
        model_dir: The trained model's folder.
        batch_size: Texts scored at once.
        max_length: Tokens read per text.

    Returns:
        The AI score (softmax probability of label 1) for each text, in the same order.
    """
    return torch.sigmoid(torch.tensor(margins(texts, model_dir, batch_size, max_length))).tolist()


def print_by_domain(df, thresholds):
    """Print, for each writing type, how often human texts are flagged and AI texts missed.

    Args:
        df: Scored rows with "label", "domain" and "score".
        thresholds: Cutoffs to compare; the first one is used for missed AI and false positives.
    """
    human = df[df["label"] == HUMAN_LABEL]
    ai = df[df["label"] == AI_LABEL]
    rows = []
    # One table row per writing type.
    for name in sorted(df["domain"].unique()):
        type_human = human[human["domain"] == name]
        type_ai = ai[ai["domain"] == name]
        row = {"source": name, "human texts": len(type_human)}
        # One column per cutoff ("-" when the type has no human texts).
        for threshold in thresholds:
            row[f"humans flagged @{threshold}"] = (
                f"{(type_human['score'] >= threshold).mean():.0%}" if len(type_human) else "-"
            )
        row["AI texts"] = len(type_ai)
        row[f"AI missed @{thresholds[0]}"] = (
            f"{(type_ai['score'] < thresholds[0]).mean():.0%}" if len(type_ai) else "-"
        )
        rows.append(row)
    table = pd.DataFrame(rows)
    flagged = human[human["score"] >= thresholds[0]]
    share = flagged["domain"].value_counts(normalize=True)
    table["share of all false positives"] = table["source"].map(
        lambda source: f"{share.get(source, 0):.0%}"
    )
    print(table.to_string(index=False))


def print_overconfidence(df, cutoff):
    """Print how many answers are wrong at a cutoff, and how confident the wrong ones were.

    Args:
        df: Scored rows with "label" and "score".
        cutoff: Score at or above which a text counts as AI.
    """
    wrong = df[(df["score"] >= cutoff) != (df["label"] == AI_LABEL)]
    # Confidence in the wrong answer
    confidence = wrong["score"].where(wrong["label"] == HUMAN_LABEL, 1 - wrong["score"])
    print(f"Wrong answers at cutoff {cutoff}: {len(wrong):,} of {len(df):,}")
    # Share of wrong answers made with more than each confidence level.
    for level in CONFIDENCE_LEVELS:
        print(f"  ...made with over {level:.1%} confidence: {(confidence > level).mean():.0%}")


def print_loss_history(model_dir):
    """Print the validation loss after each training epoch, if the run kept it.

    Args:
        model_dir: The trained model's folder (metrics.json, or a trainer_state.json inside it).
    """
    metrics = Path(model_dir) / "metrics.json"
    states = sorted(Path(model_dir).rglob("trainer_state.json"))
    # The history is in metrics.json (newer runs) or a checkpoint's trainer_state.json.
    if metrics.exists() and "log_history" in json.loads(metrics.read_text()):
        history = json.loads(metrics.read_text())["log_history"]
    elif states:
        history = json.loads(states[-1].read_text())["log_history"]
    else:
        print("No loss history saved (models trained before Oct 29 didn't keep it).")
        print(
            "Look for the per-epoch 'eval_loss' lines in the Colab output from the training run instead."
        )
        return
    # Go through the log; only evaluation entries have a validation loss.
    for entry in history:
        # Print the epoch's loss, and its F1 if it was recorded.
        if "eval_loss" in entry:
            print(
                f"  epoch {entry['epoch']:.0f}: validation loss {entry['eval_loss']:.4f}"
                + (f", F1 {entry['eval_f1']:.3f}" if "eval_f1" in entry else "")
            )
    print(
        "If validation loss went up from epoch 1 to 2, the second epoch made the model more overconfident."
    )


def main():
    """Score the validation set, print the three analyses, and save every score to a CSV.

    Side effect: writes <model dir>/validation_scores.csv.
    """
    args = parse_args()
    df = pd.read_json(args.data, lines=True)
    # Quick test: score a random sample only.
    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=SEED)
    df["domain"] = df["src"].map(domain)
    df["score"] = score(df["text"].tolist(), args.model_dir, args.batch_size, args.max_length)

    print("\n=== 1. Which writing gets flagged? (by source) ===")
    print_by_domain(df, args.thresholds)

    print(f"\n=== {TOP_FLAGGED_COUNT} human texts the model thought were most AI-like ===")
    top = (
        df[df["label"] == HUMAN_LABEL].sort_values("score", ascending=False).head(TOP_FLAGGED_COUNT)
    )
    # One line per text: score, source and the start of the text.
    for _, row in top.iterrows():
        print(f"  {row['score']:.5f}  [{row['src']}]  {row['text'][:PREVIEW_CHARS]}...")

    print("\n=== 2. How confident is it when wrong? ===")
    print_overconfidence(df, args.thresholds[0])

    print("\n=== 3. Validation loss per epoch ===")
    print_loss_history(args.model_dir)

    out = Path(args.model_dir) / "validation_scores.csv"
    df.sort_values("score", ascending=False)[["score", "label", "domain", "src", "text"]].to_csv(
        out, index=False
    )
    print(f"\nSaved all scores to {out}  (label 0 = human, 1 = AI)")


if __name__ == "__main__":
    main()
