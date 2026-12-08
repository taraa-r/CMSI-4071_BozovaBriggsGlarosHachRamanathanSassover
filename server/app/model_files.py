"""Find a released model's folder: a local copy if there is one, otherwise Hugging Face.

Each model's Hugging Face repo holds one folder named after the model version (for example
clip-mlp-20261113-0104/). The folder keeps that name in the download cache too, so the model's
version (the folder name) is the same whether it was downloaded or copied by hand.
"""

import logging
from pathlib import Path

from huggingface_hub import snapshot_download

log = logging.getLogger("realeye")


def resolve_model_dir(local_dir: Path, repo: str, revision: str, version: str) -> Path:
    """Return the folder to load a model from, downloading it first if needed.

    Args:
        local_dir: A local model folder. Used, with nothing downloaded, when it exists.
        repo: The Hugging Face model repo, such as "name/realeye-image-model".
        revision: The repo commit (hash) to download.
        version: The model folder's name inside the repo.

    Returns:
        The model folder. The model classes report a clear error if it is incomplete.

    Raises:
        Exception: from huggingface_hub when the download fails (no network, wrong repo or
            revision). The model classes' try_load() catches it, so the server still starts.
    """
    if local_dir.is_dir():
        log.info("Using local model folder %s", local_dir)
        return local_dir

    log.info("Downloading %s from Hugging Face (%s @ %s)", version, repo, revision)
    snapshot = snapshot_download(repo_id=repo, revision=revision, allow_patterns=[f"{version}/*"])
    return Path(snapshot) / version
