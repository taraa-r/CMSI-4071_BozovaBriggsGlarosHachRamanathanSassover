"""Train the small classifier on top of frozen CLIP features: real (0) or AI-generated (1).

Needs <data-dir>/features/ from extract_features.py. Uses only train + validation, never test.

The default classifier is one linear layer (512 numbers in, one score out), the "linear probe"
from Ojha et al. 2023, "Towards Universal Fake Image Detectors". With --head mlp it is two
layers instead (512 -> --hidden -> 1, with dropout), which can learn combinations of CLIP
features that a single straight boundary can't (ERROR_ANALYSIS.md). Each round it sees one random
version of every train image (clean or blur/JPEG-augmented). It tries a few weight-decay
settings (how strongly the weights are kept small) and keeps the setting and round with the
lowest validation loss. The AI cutoff is chosen later, in calibration; the 0.5 cutoff below
is only for a first look.

Run from the ml folder (seconds to minutes, CPU is fine):
    .venv/bin/python image/train_clip.py [--head mlp] [--data-dir PATH] [--compare-to OLD_MODEL_DIR]

--compare-to scores an earlier model (its head.pt, linear or mlp) on the same validation images,
so the two can be compared fairly even if the earlier one was validated on a different set of images.

Saves to ml/models/image/clip-<linear|mlp>-<date-time>/ (or --out-dir):
    head.pt                the trained head and feature scaling (mean, std). A linear head is stored
                           as weight, bias (as before); an mlp head adds "head", "hidden", "dropout"
                           and its layers under "state" (see load_head)
    config.json            CLIP version, feature and preprocessing settings, chosen settings
    metrics.json           validation results, overall and broken down (see below)
    validation_scores.csv  every validation image's score, for calibration
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from check_shortcuts import auc
from preprocess import SETTINGS as PREPROCESS

ML_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ML_DIR / "data" / "image"
MODELS_DIR = ML_DIR / "models" / "image"
SEED = 42
WEIGHT_DECAYS = [0.0, 0.01, 0.1, 1.0]  # AdamW: shrinks weights by lr x this each step
REAL_LABEL, AI_LABEL = 0, 1
FIRST_LOOK_CUTOFF = 0.5  # only for a first look; calibrate.py chooses the real cutoff
STD_FLOOR = 1e-6  # keeps the scaling from dividing by zero


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace with data_dir, out_dir, epochs, batch_size, learning_rate, head,
        hidden, dropout, compare_to and target_fpr.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--head",
        choices=["linear", "mlp"],
        default="linear",
        help="linear: one layer (default); mlp: two layers with dropout",
    )
    parser.add_argument(
        "--hidden", type=int, default=256, help="mlp only: size of the middle layer"
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="mlp only: share of the middle layer hidden each step",
    )
    parser.add_argument(
        "--compare-to", type=Path, default=None, help="earlier model folder to compare with"
    )
    parser.add_argument(
        "--target-fpr",
        type=float,
        default=0.10,
        help="false-positive rate for the comparison cutoff",
    )
    return parser.parse_args()


def check_features_current(data_dir: Path, features_dir: Path) -> None:
    """Stop if the features were built for a different set of kept images (label_styles.py rerun).

    Args:
        data_dir: The data folder (with styles.parquet).
        features_dir: The features folder (with <split>.parquet).

    Raises:
        SystemExit: If a split's features don't match the images styles.parquet keeps.
    """
    styles_path = data_dir / "styles.parquet"
    # Without styles.parquet there is nothing to compare.
    if not styles_path.exists():
        return
    styles = pd.read_parquet(styles_path, columns=["split", "row_id", "keep"])
    # Compare each split's kept images with its features.
    for split in ("train", "validation"):
        kept = set(styles[(styles.split == split) & styles.keep].row_id)
        have = set(pd.read_parquet(features_dir / f"{split}.parquet", columns=["row_id"]).row_id)
        # Stale features: stop before training on the wrong images.
        if kept != have:
            raise SystemExit(
                f"The {split} features don't match the images kept in styles.parquet "
                f"({len(have):,} vs. {len(kept):,}). Rerun extract_features.py first."
            )


def flagged_share(scores: pd.Series, cutoff: float) -> float:
    """Share of scores at or above the cutoff, rounded to 3 places.

    Args:
        scores: Model scores.
        cutoff: The cutoff.

    Returns:
        The share, e.g. 0.125.
    """
    return round(float((scores >= cutoff).mean()), 3)


def at_fpr(df: pd.DataFrame, target: float) -> dict:
    """Find the cutoff that flags `target` of the real images, and how the model does there.

    Args:
        df: Validation rows with label, score, model and style.
        target: The share of real images to flag.

    Returns:
        Dict with cutoff, recall, f1, false_positive_rate_by_real_source and recall_by_style.
    """
    real, ai = df[df.label == REAL_LABEL], df[df.label == AI_LABEL]
    cutoff = float(np.quantile(real.score, 1 - target))
    true_pos, false_pos = int((ai.score >= cutoff).sum()), int((real.score >= cutoff).sum())
    recall, precision = true_pos / len(ai), true_pos / max(true_pos + false_pos, 1)
    return {
        "cutoff": round(cutoff, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / (precision + recall), 4)
        if precision + recall
        else 0.0,
        "false_positive_rate_by_real_source": real.groupby("model")
        .score.apply(lambda scores: flagged_share(scores, cutoff))
        .to_dict(),
        "recall_by_style": ai.groupby("style")
        .score.apply(lambda scores: flagged_share(scores, cutoff))
        .to_dict(),
    }


def make_head(kind: str, dim: int, hidden: int = 256, dropout: float = 0.2) -> torch.nn.Module:
    """Build the classifier on top of CLIP: one straight boundary (linear) or two layers (mlp).

    Args:
        kind: "linear" or "mlp".
        dim: Numbers per image (512).
        hidden: mlp only: size of the middle layer.
        dropout: mlp only: share of the middle layer hidden each training step.

    Returns:
        The untrained head.
    """
    # A single layer, or two that can bend the boundary.
    if kind == "linear":
        return torch.nn.Linear(dim, 1)
    return torch.nn.Sequential(
        torch.nn.Linear(dim, hidden),  # 512 CLIP numbers -> `hidden` mini-detectors
        torch.nn.GELU(),  # the bend: each mini-detector switches on only for its pattern
        torch.nn.Dropout(dropout),  # training only: randomly hides some, so none is relied on alone
        torch.nn.Linear(hidden, 1),  # mini-detectors -> one AI score
    )


def load_head(path: Path, dim: int) -> tuple[torch.nn.Module, dict]:
    """Load a saved head.pt (linear or mlp) in eval mode, plus its feature scaling.

    Args:
        path: The head.pt file.
        dim: Numbers per image (512).

    Returns:
        (head, scale): the head, and {"mean": ..., "std": ...} for the features.
    """
    saved = torch.load(path)
    kind = saved.get("head", "linear")  # files saved before --head existed are linear
    # Linear heads are stored as plain weight and bias; mlp heads under "state".
    if kind == "linear":
        head = make_head("linear", dim)
        head.load_state_dict({"weight": saved["weight"], "bias": saved["bias"]})
    else:
        head = make_head(kind, dim, saved["hidden"], saved["dropout"])
        head.load_state_dict(saved["state"])
    return head.eval(), {"mean": saved["mean"], "std": saved["std"]}


def score_with(model_dir: Path, x_val_raw: torch.Tensor) -> np.ndarray:
    """Score L2-normalized features with a saved head.pt (and its own feature scaling).

    Args:
        model_dir: The earlier model's folder.
        x_val_raw: Validation features, L2-normalized but not standardized.

    Returns:
        Array of scores between 0 and 1.
    """
    head, scale = load_head(model_dir / "head.pt", x_val_raw.shape[-1])
    with torch.no_grad():
        logits = head((x_val_raw - scale["mean"]) / scale["std"]).squeeze(1).numpy()
    return 1 / (1 + np.exp(-logits))


def print_comparison(rows: dict, target: float) -> None:
    """Print the earlier and new models side by side.

    Args:
        rows: Dict of name -> (rates() dict, at_fpr() dict).
        target: The false-positive rate used for the second cutoff.

    Side effect: prints to stdout.
    """
    print(
        f"\nSame validation images; first-look cutoff 0.5, then the cutoff that flags {target:.0%} of real images:"
    )
    # Two lines per model.
    for name, (overall, fixed) in rows.items():
        sources = " | ".join(
            f"{source} FPR {rate:.3f}"
            for source, rate in fixed["false_positive_rate_by_real_source"].items()
        )
        print(
            f"  {name:<9} @0.5: F1 {overall['f1']:.3f}, FPR {overall['false_positive_rate']:.3f}, "
            f"AUC {overall['auc']:.3f} || @{fixed['cutoff']:.3f}: recall {fixed['recall']:.3f}, "
            f"F1 {fixed['f1']:.3f} | {sources}"
        )
        print(f"  {'':<9} recall by style @{fixed['cutoff']:.3f}: {fixed['recall_by_style']}")


def load(features_dir: Path, split: str):
    """Load one split's features (L2-normalized) and its row information.

    Args:
        features_dir: The features folder.
        split: "train" or "validation".

    Returns:
        (features, info): a float32 tensor of shape (images, views, 512) and a DataFrame.
    """
    features = np.load(features_dir / f"{split}.npy").astype(np.float32)
    # CLIP features are compared by direction.
    features /= np.linalg.norm(features, axis=-1, keepdims=True)
    return torch.from_numpy(features), pd.read_parquet(features_dir / f"{split}.parquet")


def scaler(x_train: torch.Tensor) -> dict:
    """Compute the per-feature mean and spread of the clean train images.

    After L2 normalization each of the 512 numbers is tiny (~0.04), which makes the layer learn
    very slowly; standardizing them (subtract mean, divide by spread) fixes that. Saved with the
    layer for the server.

    Args:
        x_train: Train features, shape (images, views, 512); view 0 is clean.

    Returns:
        {"mean": tensor, "std": tensor}, each of shape (512,).
    """
    clean = x_train[:, 0]
    return {"mean": clean.mean(dim=0), "std": clean.std(dim=0) + STD_FLOOR}


def train(x_train, y_train, x_val, y_val, weight_decay, args):
    """Train one head with one weight decay, keeping the round with the lowest validation loss.

    Args:
        x_train: Standardized train features, shape (images, views, 512).
        y_train: Train labels (float).
        x_val: Standardized validation features, shape (images, 512).
        y_val: Validation labels (float).
        weight_decay: AdamW weight decay.
        args: The command-line options (head, hidden, dropout, learning_rate, epochs, batch_size).

    Returns:
        (best validation loss, best round, best head state, validation loss per round).
    """
    torch.manual_seed(SEED)
    layer = make_head(args.head, x_train.shape[-1], args.hidden, args.dropout)
    optimizer = torch.optim.AdamW(
        layer.parameters(), lr=args.learning_rate, weight_decay=weight_decay
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(SEED)
    image_count, views = x_train.shape[0], x_train.shape[1]
    best, history = (float("inf"), 0, None), []
    # One round (epoch) at a time.
    for epoch in range(1, args.epochs + 1):
        view = torch.randint(views, (image_count,), generator=generator)  # one version per image
        order = torch.randperm(image_count, generator=generator)
        layer.train()  # dropout on while learning
        # One optimizer step per batch.
        for start in range(0, image_count, args.batch_size):
            batch = order[start : start + args.batch_size]
            optimizer.zero_grad()
            loss = loss_fn(layer(x_train[batch, view[batch]]).squeeze(1), y_train[batch])
            loss.backward()
            optimizer.step()
        layer.eval()  # dropout off, so validation sees the whole model
        with torch.no_grad():
            val_loss = loss_fn(layer(x_val).squeeze(1), y_val).item()
        history.append(round(val_loss, 5))
        # Keep a copy of the best round so far.
        if val_loss < best[0]:
            best = (
                val_loss,
                epoch,
                {name: value.clone() for name, value in layer.state_dict().items()},
            )
    return (*best, history)


def rates(df: pd.DataFrame) -> dict:
    """Compute counts and rates at the 0.5 first-look cutoff.

    Args:
        df: Rows with label and score.

    Returns:
        Dict with f1, accuracy, false_positive_rate, recall, precision, auc and confusion counts
        (a rate is 0.0 or None when its denominator is zero).
    """
    real, ai = df[df.label == REAL_LABEL], df[df.label == AI_LABEL]
    true_pos = int((ai.score >= FIRST_LOOK_CUTOFF).sum())
    false_neg = int((ai.score < FIRST_LOOK_CUTOFF).sum())
    false_pos = int((real.score >= FIRST_LOOK_CUTOFF).sum())
    true_neg = int((real.score < FIRST_LOOK_CUTOFF).sum())
    precision = true_pos / (true_pos + false_pos) if true_pos + false_pos else 0.0
    recall = true_pos / (true_pos + false_neg) if true_pos + false_neg else 0.0
    return {
        "f1": round(2 * precision * recall / (precision + recall), 4)
        if precision + recall
        else 0.0,
        "accuracy": round((true_pos + true_neg) / len(df), 4),
        "false_positive_rate": round(false_pos / (false_pos + true_neg), 4)
        if false_pos + true_neg
        else None,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "auc": round(auc(df.score, df.label), 4) if len(real) and len(ai) else None,
        "confusion": {
            "true_ai": true_pos,
            "missed_ai": false_neg,
            "false_alarm": false_pos,
            "true_real": true_neg,
        },
    }


def breakdown(df: pd.DataFrame) -> dict:
    """Show where the errors are: real sources and styles (false alarms), generators (misses).

    Args:
        df: Validation rows with label, score, model, style and kb.

    Returns:
        Dict of rates by real source, by style and by generator, and the score-vs-file-size
        correlation for real and AI images.
    """
    real, ai = df[df.label == REAL_LABEL], df[df.label == AI_LABEL]

    def share(scores):
        return flagged_share(scores, FIRST_LOOK_CUTOFF)

    by_generator = ai.groupby("model").score.apply(share)
    return {
        "false_positive_rate_by_real_source": real.groupby("model").score.apply(share).to_dict(),
        "false_positive_rate_by_style": real.groupby("style").score.apply(share).to_dict(),
        "recall_by_style": ai.groupby("style").score.apply(share).to_dict(),
        "recall_by_generator": by_generator.sort_values().to_dict(),
        # Does the score just follow image detail? Near 0 is good (DATASETS.md, file-size gap).
        "score_vs_file_size_spearman": {
            "real": round(float(real[["score", "kb"]].corr(method="spearman").iloc[0, 1]), 3),
            "ai": round(float(ai[["score", "kb"]].corr(method="spearman").iloc[0, 1]), 3),
        },
    }


def load_features(args):
    """Load, check and standardize the train and validation features.

    Args:
        args: The command-line options (data_dir).

    Returns:
        Dict with x_train, y_train, x_val, y_val, x_val_raw (before standardizing),
        val_info, scale and features_dir.

    Raises:
        SystemExit: If the features are stale (see check_features_current()).
    """
    features_dir = args.data_dir / "features"
    check_features_current(args.data_dir, features_dir)
    x_train, train_info = load(features_dir, "train")
    x_val, val_info = load(features_dir, "validation")
    x_val = x_val[:, 0]  # validation has only the clean version
    x_val_raw = x_val.clone()
    scale = scaler(x_train)
    return {
        "x_train": (x_train - scale["mean"]) / scale["std"],
        "y_train": torch.tensor(train_info.label.values, dtype=torch.float32),
        "x_val": (x_val - scale["mean"]) / scale["std"],
        "y_val": torch.tensor(val_info.label.values, dtype=torch.float32),
        "x_val_raw": x_val_raw,
        "val_info": val_info,
        "scale": scale,
        "features_dir": features_dir,
    }


def choose_weight_decay(data: dict, args):
    """Train once per weight decay and pick the one with the lowest validation loss.

    Args:
        data: From load_features().
        args: The command-line options.

    Returns:
        (runs, weight_decay): every run's loss, round, state and history, and the chosen decay.

    Side effect: prints each run's result and the choice.
    """
    runs = {}
    # One training run per weight decay.
    for weight_decay in WEIGHT_DECAYS:
        loss, epoch, state, history = train(
            data["x_train"], data["y_train"], data["x_val"], data["y_val"], weight_decay, args
        )
        runs[weight_decay] = {"loss": loss, "epoch": epoch, "state": state, "history": history}
        print(f"  weight decay {weight_decay:<7} best validation loss {loss:.4f} at round {epoch}")
    chosen = min(runs, key=lambda decay: runs[decay]["loss"])
    print(f"Chosen: weight decay {chosen}, round {runs[chosen]['epoch']}")
    # The best round was the last one: more rounds might help.
    if runs[chosen]["epoch"] == args.epochs:
        print(
            f"  Note: still improving at the last round; try again with --epochs {args.epochs * 2}."
        )
    return runs, chosen


def evaluate(data: dict, best: dict, args):
    """Score validation with the chosen head and report the results.

    Args:
        data: From load_features().
        best: The chosen run (state).
        args: The command-line options (head, hidden, dropout, target_fpr, compare_to).

    Returns:
        (scores, overall, details): validation rows with logit and score, the 0.5 rates, and
        the breakdown (plus at_fpr and, with --compare-to, the comparison).

    Side effect: prints the results.
    """
    layer = make_head(args.head, data["x_train"].shape[-1], args.hidden, args.dropout)
    layer.load_state_dict(best["state"])
    layer.eval()
    with torch.no_grad():
        logits = layer(data["x_val"]).squeeze(1).numpy()
    scores = data["val_info"].assign(logit=logits, score=1 / (1 + np.exp(-logits)))

    overall = rates(scores)
    print(
        f"\nValidation (first-look cutoff 0.5): F1 {overall['f1']:.3f} | accuracy {overall['accuracy']:.3f} | "
        f"false-positive rate {overall['false_positive_rate']:.3f} | AUC {overall['auc']:.3f}"
    )
    details = breakdown(scores)
    print("False-positive rate by real source:", details["false_positive_rate_by_real_source"])
    print("Score vs. file size (Spearman):", details["score_vs_file_size_spearman"])
    details[f"at_fpr_{args.target_fpr}"] = at_fpr(scores, args.target_fpr)
    # Optionally score an earlier model on the same images.
    if args.compare_to:
        old = data["val_info"].assign(score=score_with(args.compare_to, data["x_val_raw"]))
        details["comparison"] = {
            "model": str(args.compare_to),
            "validation": rates(old),
            f"at_fpr_{args.target_fpr}": at_fpr(old, args.target_fpr),
        }
        print_comparison(
            {
                "earlier": (rates(old), at_fpr(old, args.target_fpr)),
                "new": (overall, details[f"at_fpr_{args.target_fpr}"]),
            },
            args.target_fpr,
        )
    return scores, overall, details


def build_config(args, settings: dict, head_desc: str, weight_decay: float, epoch: int) -> dict:
    """Build config.json: CLIP and feature settings, preprocessing, and the chosen settings.

    Args:
        args: The command-line options.
        settings: The features' settings.json.
        head_desc: The head described in words.
        weight_decay: The chosen weight decay.
        epoch: The chosen round.

    Returns:
        The config, ready to save as JSON.
    """
    manifest_path = args.data_dir / "manifest.json"
    return {
        **settings,
        "head": (
            f"{head_desc} on L2-normalized, then standardized (head.pt mean/std) "
            "features; score = sigmoid(logit)"
        ),
        "head_kind": args.head,
        "label_meaning": {"0": "real", "1": "AI"},
        "preprocess": PREPROCESS,
        "chosen": {"weight_decay": weight_decay, "epoch": epoch},
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decays_tried": WEIGHT_DECAYS,
            "seed": SEED,
            **({"hidden": args.hidden, "dropout": args.dropout} if args.head == "mlp" else {}),
        },
        "dataset_revision": json.loads(manifest_path.read_text()).get("dataset_revision")
        if manifest_path.exists()
        else None,
    }


def save_model(args, data, head_desc, runs, weight_decay, results) -> None:
    """Write head.pt, config.json, metrics.json and validation_scores.csv.

    Args:
        args: The command-line options.
        data: From load_features().
        head_desc: The head described in words, for config.json.
        runs: Every weight decay's run.
        weight_decay: The chosen weight decay.
        results: (scores, overall, details) from evaluate().

    Side effect: creates the model folder and writes four files to it.
    """
    scores, overall, details = results
    best = runs[weight_decay]
    settings = json.loads((data["features_dir"] / "settings.json").read_text())
    out_dir = args.out_dir or MODELS_DIR / f"clip-{args.head}-{datetime.now():%Y%m%d-%H%M}"
    out_dir.mkdir(parents=True, exist_ok=True)
    scaling = {"mean": data["scale"]["mean"], "std": data["scale"]["std"]}
    # Linear heads keep the original flat format, so older readers still work.
    if args.head == "linear":
        saved = {**best["state"], **scaling}
    else:
        saved = {
            "head": "mlp",
            "hidden": args.hidden,
            "dropout": args.dropout,
            "state": best["state"],
            **scaling,
        }
    torch.save(saved, out_dir / "head.pt")
    config = build_config(args, settings, head_desc, weight_decay, best["epoch"])
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    (out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "validation": overall,
                **details,
                "validation_loss_by_weight_decay": {
                    str(decay): run["history"] for decay, run in runs.items()
                },
                "train_images": len(data["y_train"]),
                "validation_images": len(data["y_val"]),
            },
            indent=2,
        )
    )
    scores[["row_id", "label", "model", "style", "kb", "logit", "score"]].to_csv(
        out_dir / "validation_scores.csv", index=False
    )
    print(f"\nSaved to {out_dir}")


def main():
    """Train the head on CLIP features, choose the weight decay, report and save the model.

    Raises:
        SystemExit: If the features are stale.

    Side effect: prints progress and results, and writes the model folder.
    """
    args = parse_args()
    data = load_features(args)
    dim = data["x_train"].shape[-1]
    head_desc = (
        f"linear {dim} -> 1"
        if args.head == "linear"
        else f"mlp {dim} -> {args.hidden} (GELU, dropout {args.dropout}) -> 1"
    )
    print(
        f"Train {len(data['y_train']):,} images x {data['x_train'].shape[1]} versions | "
        f"validation {len(data['y_val']):,} | head: {head_desc}"
    )
    runs, weight_decay = choose_weight_decay(data, args)
    results = evaluate(data, runs[weight_decay], args)
    save_model(args, data, head_desc, runs, weight_decay, results)


if __name__ == "__main__":
    main()
