# Publishing a new model version

The server downloads both models from two public Hugging Face model repos the first time it
starts: `tara-r/realeye-text-model` and `tara-r/realeye-image-model`. Each repo holds one folder
named after the model version, and `app/config.py` pins each repo to one commit, so the server
always loads exactly the files that were tested.

You only need this page when a model is retrained. Uploading needs a Hugging Face account with
write access to the repos and the command-line tool:

```
.venv/bin/python -m pip install "huggingface_hub[cli]"
.venv/bin/huggingface-cli login        # paste a token with "write" access from huggingface.co/settings/tokens
```

## 1. Upload the new folder

Put the new model folder in `server/models/`, then from the repo root (with the server venv
active), for example for a new image model:

```
huggingface-cli upload tara-r/realeye-image-model server/models/<new-version> <new-version> \
  --include "head.pt" "config.json" "calibration.json"
```

For the text model, upload the whole folder to `tara-r/realeye-text-model` (no `--include`).

## 2. Point the server at it

In `app/config.py`, set the model's `*_MODEL_VERSION` to the new folder name and
`*_MODEL_REVISION` to the repo's new commit hash (the "History" tab on the repo page). Then bump
`RULE_VERSION` if the cutoff changed.

## 3. Check it

From the `server` folder, download and load both models without the local folders:

```
REALEYE_TEXT_MODEL_DIR=/nonexistent REALEYE_IMAGE_MODEL_DIR=/nonexistent .venv/bin/python -m app.download_models
```

It prints "ready" for each model. Then run the tests.
