"""Download and load both released models once, and fail loudly if either cannot be loaded.

The server downloads the models on its own the first time it starts. This command does it ahead
of time (for example before a demo, so the first start is quick), and checks the model settings
in config.py.

Run it from the server folder with:
    .venv/bin/python -m app.download_models
"""

import logging

from . import config
from .image_classifier import ImageClassifier
from .model_files import resolve_model_dir
from .text_classifier import TextClassifier


def main() -> None:
    """Download (if needed) and load each model, printing where it came from.

    Raises:
        Exception: if a model cannot be downloaded or loaded.
    """
    logging.basicConfig(level=logging.INFO)
    text_dir = resolve_model_dir(
        config.TEXT_MODEL_DIR,
        config.TEXT_MODEL_REPO,
        config.TEXT_MODEL_REVISION,
        config.TEXT_MODEL_VERSION,
    )
    image_dir = resolve_model_dir(
        config.IMAGE_MODEL_DIR,
        config.IMAGE_MODEL_REPO,
        config.IMAGE_MODEL_REVISION,
        config.IMAGE_MODEL_VERSION,
    )
    # Loading also downloads CLIP for the image model.
    text_model = TextClassifier(text_dir)
    image_model = ImageClassifier(image_dir)
    print(f"Text model {text_model.version} ready (from {text_dir})")
    print(f"Image model {image_model.version} ready (from {image_dir})")


if __name__ == "__main__":
    main()
