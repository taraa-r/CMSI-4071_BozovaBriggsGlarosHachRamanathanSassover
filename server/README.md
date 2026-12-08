# RealEye server (Server CSC)

The analysis API the Chrome extension calls. It is written in Python with FastAPI.
Setup is in the [root README](../README.md). The request and response format is in
[docs/api-contract.md](../docs/api-contract.md).

## Models

The server downloads both models from public Hugging Face model repos the first time it starts,
at the commit set in `app/config.py`, and reuses the cached copy after that (about 900 MB in all).
No manual download is needed, but the first start takes a few minutes while the models download;
the server answers once they are loaded. To use a model folder you already have instead, put it at
`models/<version>` or point the matching `*_MODEL_DIR` setting at it. To publish a retrained
model, see [publish-models.md](publish-models.md).

## Run it

From this `server` folder:

```
.venv/bin/python -m uvicorn app.main:app --reload
```

- http://127.0.0.1:8000/health shows whether the text and image models loaded.
- http://127.0.0.1:8000/docs is a page for trying the API in the browser.

On Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`.

## Run the tests

```
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

The tests use small stand-ins for both models, so they don't download anything. They check the
API's responses and errors, the rate limit, the image limits, image preparation, and the warning
rule.

## How a request is handled

`POST /analyze` takes up to 10 items. Each item goes through its own checks:

```
text  -> 200-5,000 characters? English? -> text model --------------------\
                                                                           > warning rule -> result
image -> format, size and dimension limits -> C2PA + SynthID (5 s limit) -->
                                           \-> 288 px or larger? -> image model -/
```

## Files

| File | What it does |
|---|---|
| `app/main.py` | Creates the app and holds the two routes, `GET /health` and `POST /analyze` |
| `app/errors.py` | The 16 MiB body limit and the JSON error format for every error |
| `app/schemas.py` | Request and response shapes. FastAPI rejects requests that don't match them |
| `app/config.py` | Settings: model repos and versions, text length limits, rule version |
| `app/model_files.py` | Finds a model folder locally or downloads it from Hugging Face |
| `app/download_models.py` | Downloads and loads both models ahead of time, to check the model settings |
| `app/language.py` | Checks that a text is English before scoring it |
| `app/text_classifier.py` | Loads the text model and its calibration, and scores texts |
| `app/image_preprocess.py` | Turns an image into the 288 px square JPEG the image model was trained on |
| `app/image_classifier.py` | Loads the image model (CLIP plus a small head) and scores images |
| `app/image_validation.py` | Checks image format, file size, dimensions and pixel count |
| `app/detector_runner.py` | Runs C2PA and SynthID at the same time with a shared 5-second limit |
| `app/c2pa_check.py` | Verifies an image's C2PA Content Credentials and reads how they say it was made (camera, by hand, AI, ...) |
| `app/rate_limit.py` | Allows 60 requests per minute from each IP address, then returns 429 |
| `app/warning_rule.py` | Combines an item's findings into Possible AI, inconclusive, or unable to analyze |
| `c2pa-trust-list.pem` | Certificates of the C2PA signers the server trusts |
| `c2pa_test.jpg` | A sample image with C2PA credentials, for manual testing |
| `tests/` | pytest tests (`c2pa_signing.py` signs test images with a throwaway certificate) |
| `publish-models.md` | How to upload a retrained model to Hugging Face |

## Settings

Set these environment variables before starting the server to change the defaults.

| Variable | Default | Meaning |
|---|---|---|
| `REALEYE_TEXT_MODEL_DIR` | `models/distilroberta-base-20261030-0247` | Local text model folder; used instead of downloading when it exists |
| `REALEYE_TEXT_MODEL_REPO` | set in `config.py` | Hugging Face repo with the text model |
| `REALEYE_TEXT_MODEL_REVISION` | set in `config.py` | Commit of that repo to download |
| `REALEYE_IMAGE_MODEL_DIR` | `models/clip-mlp-20261113-0104` | Local image model folder; used instead of downloading when it exists |
| `REALEYE_IMAGE_MODEL_REPO` | set in `config.py` | Hugging Face repo with the image model |
| `REALEYE_IMAGE_MODEL_REVISION` | set in `config.py` | Commit of that repo to download |
| `REALEYE_ENGLISH_MIN_CONFIDENCE` | `0.5` | How sure the language check must be that a text is English |

## Not finished yet

- **C2PA:** only credentials whose signer is on `c2pa-trust-list.pem` are trusted. Most webpage
  images have no credentials at all, because sites usually strip them when resizing images.
- **SynthID:** always `unavailable`. No authorized detector is available to outside apps, so it is
  left out of the explanations users see; `detector_runner.check_synthid` is the placeholder.
