"""Runs the released image model exactly as it was trained, calibrated, and tested.

Pipeline (matches ml/image/evaluate_test.py score_test and ml/image/extract_features.py encode):
  normalize_image (image_preprocess.py) -> CLIP image features (512 numbers, stored as float16
  in training) -> L2-normalize -> standardize with head.pt's mean and std -> head -> logit
  -> Platt calibration: estimate = sigmoid(a * logit + b) -> "ai" if estimate >= cutoff

The model folder holds head.pt (the small trained head), config.json (which CLIP model and
revision the head was trained on) and calibration.json. CLIP itself is downloaded from Hugging
Face at that pinned revision.
"""

import io
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from .image_preprocess import normalize_image

log = logging.getLogger("realeye")

# Images scored at once by predict(); the extension sends at most 10.
DEFAULT_BATCH_SIZE = 16


@dataclass
class ImagePrediction:
    """The model's answer for one image."""

    estimate: float  # calibrated AI likelihood, 0 to 1
    label: str  # "ai" or "human"


def make_head(kind: str, dim: int, hidden: int, dropout: float) -> torch.nn.Module:
    """Build the head's layers, as ml/image/train_clip.py make_head does.

    Args:
        kind: "linear" or "mlp".
        dim: Numbers per image (512).
        hidden: mlp only: size of the middle layer.
        dropout: mlp only: dropout share (inactive in eval mode).

    Returns:
        The untrained head.
    """
    if kind == "linear":
        return torch.nn.Linear(dim, 1)
    return torch.nn.Sequential(
        torch.nn.Linear(dim, hidden),
        torch.nn.GELU(),
        torch.nn.Dropout(dropout),
        torch.nn.Linear(hidden, 1),
    )


def load_head(path: Path, dim: int) -> tuple[torch.nn.Module, torch.Tensor, torch.Tensor]:
    """Load head.pt in eval mode, plus its feature scaling (ml/image/train_clip.py load_head).

    Args:
        path: The head.pt file.
        dim: Numbers per image (512).

    Returns:
        (head, mean, std).
    """
    saved = torch.load(path, map_location="cpu")
    kind = saved.get("head", "linear")  # files saved before mlp heads existed are linear
    if kind == "linear":
        head = make_head("linear", dim, 0, 0.0)
        head.load_state_dict({"weight": saved["weight"], "bias": saved["bias"]})
    else:
        head = make_head(kind, dim, saved["hidden"], saved["dropout"])
        head.load_state_dict(saved["state"])
    return head.eval(), saved["mean"].float(), saved["std"].float()


class ImageClassifier:
    """The released image model and its calibration, loaded from one model folder."""

    def __init__(self, model_dir: Path):
        """Load config.json, calibration.json, CLIP at its pinned revision, and head.pt.

        Args:
            model_dir: The model folder.

        Raises:
            OSError: if the folder or one of its files is missing, or CLIP cannot be downloaded.
            ValueError: if calibration.json does not use Platt scaling.
            KeyError: if a JSON file is missing a setting.
        """
        settings = json.loads((model_dir / "config.json").read_text())
        calibration = json.loads((model_dir / "calibration.json").read_text())
        if calibration.get("method") != "platt":
            raise ValueError(f"{model_dir}/calibration.json must use Platt scaling (method: platt)")
        # Platt scaling: estimate = sigmoid(platt_slope * logit + platt_intercept).
        self.platt_slope = float(calibration["a"])
        self.platt_intercept = float(calibration["b"])
        self.cutoff = float(calibration["cutoff"])
        self.version = model_dir.name

        clip_model, clip_revision = settings["clip_model"], settings["clip_revision"]
        self.model = CLIPModel.from_pretrained(clip_model, revision=clip_revision).eval()
        self.processor = CLIPProcessor.from_pretrained(clip_model, revision=clip_revision)
        self.head, self.mean, self.std = load_head(
            model_dir / "head.pt", self.model.config.projection_dim
        )

    @classmethod
    def try_load(cls, model_dir: Path) -> "ImageClassifier | None":
        """Load the model, or return None (and log why) so the server can still start.

        Args:
            model_dir: The model folder.

        Returns:
            The loaded classifier, or None if loading failed.
        """
        try:
            classifier = cls(model_dir)
        except Exception as error:  # missing folder or file, no network for CLIP, bad calibration
            log.warning("Image model not loaded from %s: %s", model_dir, error)
            return None
        log.info("Loaded image model %s (cutoff %.4f)", classifier.version, classifier.cutoff)
        return classifier

    def predict(
        self, images: list[bytes], batch_size: int = DEFAULT_BATCH_SIZE
    ) -> list[ImagePrediction]:
        """Score images with the model and calibration.

        Args:
            images: The original image files' bytes (already validated).
            batch_size: How many images CLIP reads at once.

        Returns:
            One prediction per image, in the same order.
        """
        predictions = []
        # Score the images batch_size at a time, to limit memory use.
        for start in range(0, len(images), batch_size):
            predictions.extend(self._predict_batch(images[start : start + batch_size]))
        return predictions

    def _predict_batch(self, batch_images: list[bytes]) -> list[ImagePrediction]:
        """Score one batch of images.

        Args:
            batch_images: The original image files' bytes.

        Returns:
            One prediction per image, in the same order.
        """
        prepared = [
            Image.open(io.BytesIO(normalize_image(data))).convert("RGB") for data in batch_images
        ]
        pixels = self.processor(images=prepared, return_tensors="pt")
        with torch.no_grad():
            features = self.model.get_image_features(**pixels).float()
            # Training stored features as float16; round the same way so scores match.
            features = features.half().float()
            features = features / features.norm(dim=-1, keepdim=True)
            logits = self.head((features - self.mean) / self.std).squeeze(1).tolist()

        predictions = []
        # Calibrate each logit into an estimate (Platt scaling) and compare it with the cutoff.
        for logit in logits:
            estimate = 1 / (1 + math.exp(-(self.platt_slope * logit + self.platt_intercept)))
            predictions.append(
                ImagePrediction(
                    estimate=estimate, label="ai" if estimate >= self.cutoff else "human"
                )
            )
        return predictions
