# RealEye server (Server CSC)

The analysis API the Chrome extension calls. It is written in Python with FastAPI.
Setup and the "Get the text model" step are in the [root README](../README.md). The request and
response format is in [docs/api-contract.md](../docs/api-contract.md).

## Run it

From this `server` folder:

```
.venv/bin/python -m uvicorn app.main:app --reload
```

- http://127.0.0.1:8000/health shows whether the text model loaded.
- http://127.0.0.1:8000/docs is a page for trying the API in the browser.

On Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`.

## Run the tests

```
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

The tests use a small stand-in for the text model, so they don't need the model download. They
check the API's responses and errors, the rate limit, the image limits, and the warning rule.

## How a request is handled

`POST /analyze` takes up to 10 items. Each item goes through its own checks:

```
text  -> 200-5,000 characters? English? -> text model --------------------\
                                                                           > warning rule -> result
image -> format, size and dimension limits -> C2PA + SynthID (5 s limit) -/
```

## Files

| File | What it does |
|---|---|
| `app/main.py` | Creates the app and holds the two routes, `GET /health` and `POST /analyze` |
| `app/errors.py` | The 16 MiB body limit and the JSON error format for every error |
| `app/schemas.py` | Request and response shapes. FastAPI rejects requests that don't match them |
| `app/config.py` | Settings: model folder, text length limits, rule version |
| `app/language.py` | Checks that a text is English before scoring it |
| `app/text_classifier.py` | Loads the text model and its calibration, and scores texts |
| `app/image_validation.py` | Checks image format, file size, dimensions and pixel count |
| `app/detector_runner.py` | Runs C2PA and SynthID at the same time with a shared 5-second limit |
| `app/c2pa_check.py` | Reads and verifies C2PA Content Credentials in an image |
| `app/rate_limit.py` | Allows 60 requests per minute from each IP address, then returns 429 |
| `app/warning_rule.py` | Combines an item's findings into Possible AI, inconclusive, or unable to analyze |
| `c2pa-trust-list.pem` | Certificates of the C2PA signers the server trusts |
| `c2pa_test.jpg` | A sample image with C2PA credentials, for manual testing |
| `tests/` | pytest tests |

## Settings

Set these environment variables before starting the server to change the defaults.

| Variable | Default | Meaning |
|---|---|---|
| `REALEYE_TEXT_MODEL_DIR` | `models/distilroberta-base-20261030-0247` | Folder with the text model and `calibration.json` |
| `REALEYE_ENGLISH_MIN_CONFIDENCE` | `0.5` | How sure the language check must be that a text is English |

## Not finished yet

- **Image model:** images get no model estimate yet (`classifier.reason` is `not_available`).
- **C2PA:** the check verifies the signature but doesn't read the AI assertion yet, so it never
  reports `verified_ai_assertion` or `verified_no_ai_assertion`.
- **SynthID:** always `unavailable`. No authorized detector is connected.
