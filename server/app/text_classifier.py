"""Runs the released text model exactly as it was trained, calibrated, and tested.

Pipeline (matches ml/text/analyze_errors.py and ml/text/calibrate.py):
  tokenize (first 512 tokens) -> model logits -> margin = logit[AI] - logit[human]
  -> Platt calibration: estimate = sigmoid(a * margin + b) -> "ai" if estimate >= cutoff
"""

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import MAX_TOKENS

log = logging.getLogger("realeye")

# Output positions of the model's two classes.
HUMAN_LABEL = 0
AI_LABEL = 1

# Texts scored at once by predict().
DEFAULT_BATCH_SIZE = 16


@dataclass
class TextPrediction:
    """The model's answer for one text."""

    estimate: float  # calibrated AI likelihood, 0 to 1
    label: str  # "ai" or "human"
    analyzed_chars: int  # characters actually read by the model (first 512 tokens)
    total_chars: int


class TextClassifier:
    """The released text model and its calibration, loaded from one model folder."""

    def __init__(self, model_dir: Path):
        """Load the tokenizer, model, and calibration.json.

        Args:
            model_dir: The model folder.

        Raises:
            OSError: if the folder or one of its files is missing.
            ValueError: if calibration.json does not use Platt scaling.
            KeyError: if calibration.json is missing a, b or cutoff.
        """
        calibration = json.loads((model_dir / "calibration.json").read_text())
        if calibration.get("method") != "platt":
            raise ValueError(f"{model_dir}/calibration.json must use Platt scaling (method: platt)")
        # Platt scaling: estimate = sigmoid(platt_slope * margin + platt_intercept).
        self.platt_slope = float(calibration["a"])
        self.platt_intercept = float(calibration["b"])
        self.cutoff = float(calibration["cutoff"])
        self.version = model_dir.name
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()

    @classmethod
    def try_load(cls, model_dir: Path) -> "TextClassifier | None":
        """Load the model, or return None (and log why) so the server can still start.

        Args:
            model_dir: The model folder.

        Returns:
            The loaded classifier, or None if loading failed.
        """
        try:
            classifier = cls(model_dir)
        except Exception as error:  # missing folder, missing file, bad calibration
            log.warning("Text model not loaded from %s: %s", model_dir, error)
            return None
        log.info("Loaded text model %s (cutoff %.4f)", classifier.version, classifier.cutoff)
        return classifier

    def predict(
        self, texts: list[str], batch_size: int = DEFAULT_BATCH_SIZE
    ) -> list[TextPrediction]:
        """Score texts with the model and calibration.

        Args:
            texts: The texts, already normalized.
            batch_size: How many texts the model reads at once.

        Returns:
            One prediction per text, in the same order.
        """
        predictions = []
        # Score the texts one batch at a time.
        for start in range(0, len(texts), batch_size):
            predictions.extend(self._predict_batch(texts[start : start + batch_size]))
        return predictions

    def _predict_batch(self, batch_texts: list[str]) -> list[TextPrediction]:
        """Score one batch of texts.

        Args:
            batch_texts: The texts in this batch.

        Returns:
            One prediction per text, in the same order.
        """
        encoded = self.tokenizer(
            batch_texts,
            truncation=True,
            max_length=MAX_TOKENS,
            padding=True,
            return_tensors="pt",
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
        )
        offsets = encoded.pop("offset_mapping")
        special = encoded.pop("special_tokens_mask")
        with torch.no_grad():
            logits = self.model(**encoded).logits.float()
        margins = (logits[:, AI_LABEL] - logits[:, HUMAN_LABEL]).tolist()

        predictions = []
        # Turn each text's margin into a calibrated estimate, and find how much text was read.
        for i, text in enumerate(batch_texts):
            # Where each real (non-special) token ends in the text; the last one is how far
            # the model read.
            ends = [
                int(end)
                for (_, end), is_special in zip(offsets[i].tolist(), special[i].tolist())
                if not is_special
            ]
            estimate = 1 / (1 + math.exp(-(self.platt_slope * margins[i] + self.platt_intercept)))
            predictions.append(
                TextPrediction(
                    estimate=estimate,
                    label="ai" if estimate >= self.cutoff else "human",
                    analyzed_chars=max(ends, default=0),
                    total_chars=len(text),
                )
            )
        return predictions
