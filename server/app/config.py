"""Server settings. Each can be overridden with an environment variable."""

import os
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parent.parent

# Where each released model comes from. The server downloads it from its public Hugging Face
# repo the first time it starts and then uses the cached copy, so no one has to download model
# files by hand. Each repo holds one folder named after the model version; the revision is the
# repo's commit hash, so the files can never change underneath the server.
#
# For development, *_MODEL_DIR can point at a local model folder instead; when that folder
# exists it is used and nothing is downloaded.
TEXT_MODEL_REPO = os.environ.get("REALEYE_TEXT_MODEL_REPO", "tara-r/realeye-text-model")
TEXT_MODEL_REVISION = os.environ.get(
    "REALEYE_TEXT_MODEL_REVISION", "add11be7c31dce4d48152f433e92ebedcf05a9b0"
)
TEXT_MODEL_VERSION = "distilroberta-base-20261030-0247"
TEXT_MODEL_DIR = Path(
    os.environ.get("REALEYE_TEXT_MODEL_DIR", SERVER_DIR / "models" / TEXT_MODEL_VERSION)
)

IMAGE_MODEL_REPO = os.environ.get("REALEYE_IMAGE_MODEL_REPO", "tara-r/realeye-image-model")
IMAGE_MODEL_REVISION = os.environ.get(
    "REALEYE_IMAGE_MODEL_REVISION", "be04cd8d4bb8e4c38b9b63d358ba825fc5097135"
)
IMAGE_MODEL_VERSION = "clip-mlp-20261113-0104"
IMAGE_MODEL_DIR = Path(
    os.environ.get("REALEYE_IMAGE_MODEL_DIR", SERVER_DIR / "models" / IMAGE_MODEL_VERSION)
)

# Version of the warning rule in warning_rule.py. Change it whenever the rule or thresholds change.
RULE_VERSION = "rule-1.1"

# Text limits, in characters after whitespace normalization (SRS 5.5.3).
MIN_TEXT_CHARS = 200
MAX_TEXT_CHARS = 5000

# Tokens the text model reads, the same as in training, calibration, and testing.
MAX_TOKENS = 512

# Images smaller than this on their shorter side get no image-model estimate: the model was
# tested only on images at least this large (ml/image/DATASETS.md). C2PA and SynthID still run.
MIN_IMAGE_MODEL_SIDE = 288

# A text counts as English when English is the detector's top language with at least this confidence.
ENGLISH_MIN_CONFIDENCE = float(os.environ.get("REALEYE_ENGLISH_MIN_CONFIDENCE", 0.5))

LIMITATION = "Not all AI-generated content contains detectable credentials or watermarks."
