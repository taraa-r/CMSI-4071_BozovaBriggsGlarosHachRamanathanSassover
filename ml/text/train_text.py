"""Fine-tune a pretrained model to classify text as human (0) or AI-generated (1).

Needs ml/data/text/ from prepare_data.py. Uses only train + validation — never test.

Run from the ml folder:
    Quick laptop check (a few minutes, catches bugs, scores mean nothing):
        python text/train_text.py --limit 200 --epochs 1 --max-length 128
    Real run (on a GPU, e.g. Google Colab):
        python text/train_text.py

Saves the model, tokenizer, and validation metrics to ml/models/text/<run name>/.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

ML_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ML_DIR / "data" / "text"
MODELS_DIR = ML_DIR / "models" / "text"
HUMAN_LABEL = 0
AI_LABEL = 1
LABELS = {HUMAN_LABEL: "human", AI_LABEL: "ai"}
# Exact base-model versions (Hugging Face commits), so every run starts from the same weights.
BASE_MODEL_REVISIONS = {
    "distilbert/distilroberta-base": "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b",  # unchanged since Feb 19, 2024
}

# Training settings that are not command-line options.
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1  # share of training steps spent ramping up the learning rate
EVAL_BATCH_MULTIPLIER = 2  # evaluation needs no gradients, so it can use bigger batches
LOGGING_STEPS = 50
DEFAULT_CUTOFF = 0.5  # validation metrics here use 0.5; calibrate.py chooses the real cutoff


def parse_args():
    """Read the command-line options.

    Returns:
        The options (see --help).
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="distilbert/distilroberta-base",
        help="Base model from DATASETS.md (or FacebookAI/roberta-base to compare)",
    )
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Tokens per text; longer texts are cut off for the model",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Use only this many train and validation rows (for quick tests)",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.1,
        help="Train toward 95/5 instead of 100/0 so scores don't pile up at 0.999+ (0 = off)",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Hugging Face commit of the base model (default: the pinned one in BASE_MODEL_REVISIONS)",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def compute_metrics(eval_pred):
    """Compute validation metrics at the default 0.5 cutoff. The real cutoff is chosen in a later step.

    Args:
        eval_pred: (logits, labels) for the validation set, from the Trainer.

    Returns:
        accuracy, f1, precision, recall and false_positive_rate. A rate whose denominator is
        zero is reported as 0.0.
    """
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    tp = int(((preds == AI_LABEL) & (labels == AI_LABEL)).sum())
    fp = int(((preds == AI_LABEL) & (labels == HUMAN_LABEL)).sum())
    fn = int(((preds == HUMAN_LABEL) & (labels == AI_LABEL)).sum())
    tn = int(((preds == HUMAN_LABEL) & (labels == HUMAN_LABEL)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "accuracy": (tp + tn) / len(labels),
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,  # humans wrongly flagged as AI
    }


def load_data(args):
    """Load train.jsonl and validation.jsonl, cut down to --limit rows each if given.

    Args:
        args: The command-line options.

    Returns:
        A DatasetDict with "train" and "validation".
    """
    data = load_dataset(
        "json",
        data_files={
            "train": str(DATA_DIR / "train.jsonl"),
            "validation": str(DATA_DIR / "validation.jsonl"),
        },
    )
    # Quick test: keep a random --limit rows of each split.
    if args.limit:
        # Cut each split down the same way.
        for split in data:
            data[split] = (
                data[split].shuffle(seed=args.seed).select(range(min(args.limit, len(data[split]))))
            )
    return data


def base_model_revision(args):
    """Choose the base model's Hugging Face commit, warning if it isn't pinned.

    Args:
        args: The command-line options.

    Returns:
        --revision if given, else the pinned revision, else None (the latest version).
    """
    revision = args.revision or BASE_MODEL_REVISIONS.get(args.model)
    # An unpinned model can change on Hugging Face, so the run couldn't be repeated exactly.
    if revision is None:
        print(
            f"WARNING: no pinned revision for {args.model}; using the latest version. "
            "Add it to BASE_MODEL_REVISIONS or pass --revision so the run can be reproduced."
        )
    return revision


def device_name():
    """Name the device training will use.

    Returns:
        "cuda (GPU)", "mps (Apple GPU)" or "cpu".
    """
    # Prefer an NVIDIA GPU, then an Apple GPU.
    if torch.cuda.is_available():
        return "cuda (GPU)"
    elif torch.backends.mps.is_available():
        return "mps (Apple GPU)"
    return "cpu"


def build_trainer(args, model, tokenizer, data, out_dir):
    """Set up the Hugging Face Trainer.

    Args:
        args: The command-line options.
        model: The base model with a new two-label head.
        tokenizer: Its tokenizer.
        data: The tokenized train and validation sets.
        out_dir: The run folder; checkpoints go in out_dir/checkpoints.

    Returns:
        The Trainer, ready to train.
    """
    return Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(out_dir / "checkpoints"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size * EVAL_BATCH_MULTIPLIER,
            learning_rate=args.learning_rate,
            weight_decay=WEIGHT_DECAY,
            warmup_ratio=WARMUP_RATIO,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            # Keep the epoch whose confidence best matched reality. F1 is already above target;
            # overconfidence is the problem, and validation loss is what measures it.
            metric_for_best_model="eval_loss",
            label_smoothing_factor=args.label_smoothing,
            fp16=torch.cuda.is_available(),
            logging_steps=LOGGING_STEPS,
            report_to="none",
            seed=args.seed,
        ),
        train_dataset=data["train"],
        eval_dataset=data["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )


def dataset_revision():
    """Read the MAGE revision prepare_data.py recorded.

    Returns:
        The revision from data/text/manifest.json, or "not recorded".
    """
    # Older manifests, or a missing one, have no revision.
    if (DATA_DIR / "manifest.json").exists():
        return json.loads((DATA_DIR / "manifest.json").read_text()).get(
            "dataset_revision", "not recorded"
        )
    return "not recorded"


def run_record(run_name, args, revision, device, data, metrics, history):
    """Build the run's metrics.json record (SRS 5.3.4.7, 5.3.4.11).

    Args:
        run_name: The run folder's name.
        args: The command-line options.
        revision: The base model's commit, or None.
        device: The device name.
        data: The train and validation sets.
        metrics: The final validation metrics from trainer.evaluate().
        history: The Trainer's log after every epoch.

    Returns:
        The record, ready to save as JSON.
    """
    return {
        "run": run_name,
        "base_model": args.model,
        "base_model_revision": revision or "latest (not pinned)",
        "dataset": "yaful/MAGE (see data/text/manifest.json)",
        "dataset_revision": dataset_revision(),
        "trained": datetime.now().isoformat(timespec="seconds"),
        "device": device,
        "settings": vars(args),
        "train_rows": len(data["train"]),
        "validation_rows": len(data["validation"]),
        "validation_metrics_at_0.5": {
            name.removeprefix("eval_"): value for name, value in metrics.items()
        },
        # Loss and metrics after every epoch (the checkpoints folder holding this gets deleted).
        "log_history": history,
    }


def main():
    """Fine-tune the base model on train, keep the best epoch by validation loss, and save it.

    Side effect: writes the model, tokenizer and metrics.json to models/text/<run name>/.
    """
    args = parse_args()
    # Seed every random generator before the model is built, so its new final layer starts
    # from the same weights each run and the whole run can be repeated exactly.
    set_seed(args.seed)
    run_name = f"{args.model.split('/')[-1]}-{datetime.now():%Y%m%d-%H%M}"
    # Quick-test runs are named so they are not mistaken for real ones.
    if args.limit:
        run_name += f"-limit{args.limit}"
    out_dir = MODELS_DIR / run_name

    data = load_data(args)

    revision = base_model_revision(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    data = data.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=args.max_length),
        batched=True,
        remove_columns=["text", "src"],
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        revision=revision,
        num_labels=len(LABELS),
        id2label=LABELS,
        label2id={name: label_id for label_id, name in LABELS.items()},
    )

    device = device_name()
    print(f"Training {args.model} on {len(data['train']):,} texts using {device}")

    trainer = build_trainer(args, model, tokenizer, data, out_dir)
    trainer.train()
    history = list(trainer.state.log_history)  # before evaluate() adds a repeat of the last epoch

    metrics = trainer.evaluate()
    trainer.save_model(str(out_dir))  # model + tokenizer, loadable with from_pretrained(out_dir)
    record = run_record(run_name, args, revision, device, data, metrics, history)
    (out_dir / "metrics.json").write_text(json.dumps(record, indent=2))

    validation_metrics = record["validation_metrics_at_0.5"]
    print(
        f"\nValidation (cutoff {DEFAULT_CUTOFF}): F1 {validation_metrics['f1']:.3f} | "
        f"accuracy {validation_metrics['accuracy']:.3f} | "
        f"false-positive rate {validation_metrics['false_positive_rate']:.3f}"
    )
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
