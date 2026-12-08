# RealEye — Progress

*Last updated: December 7, 2026*

## Build plan

| Stage | What | Status |
|---|---|---|
| 0 | Repo setup: `extension/`, `server/`, `ml/` | ✅ Done |
| 1 | Agree on the API contract (`docs/api-contract.md`) | ✅ Done |
| 2 | End-to-end skeleton with a **fake** model: popup → page text → server → results in popup | ✅ Done (tested Oct 13) |
| 3 | Three parallel tracks (see below) | ✅ Mostly done (see "Not done yet") |
| 4 | Replace the fake model with the real trained models | ✅ Text model connected (Nov 7); image model connected (Dec 7). Both download from Hugging Face automatically |
| 5 | Share links (SQLite, 7-day expiry) | Not started |
| 6 | Testing: accessibility, keyboard, timing targets (SRS 5.4), held-out model evaluation | 🟡 Held-out evaluation done for both models; server and extension have automated tests |
| 7 | Deploy the server on an HTTPS Linux host; package the extension | 🟡 Not hosted: the server runs locally, and the models download from Hugging Face automatically. Free Docker hosting on Hugging Face now needs a paid plan |

### Stage 3 tracks

| Track | Work | Status |
|---|---|---|
| **A. Extension + page** | Scans over 10 items (multiple requests), results panel, inline warning labels on the page, help view, tutorial | ✅ Done for text. Image extraction not started |
| **B. Server** | Input limits (text length/language, image size/format), 413/429 errors, the warning rule as a tested function, C2PA check | ✅ Done. The 403 origin check is not implemented |
| **C. ML** | Datasets, splits, fine-tuning, thresholds chosen on validation data, F1 ≥ 0.75 and false-positive rate ≤ 10% | ✅ Done for both models (results below) |

## Model results on the held-out test sets

| Model | F1 (target ≥ 0.75) | False-positive rate (target ≤ 10%) | Details |
|---|---|---|---|
| Text: `distilroberta-base-20261030-0247` | 0.893 | 5.9% | `ml/text/ERROR_ANALYSIS.md` |
| Image: `clip-mlp-20261113-0104` | 0.847 | 7.2% | `ml/image/FINAL_TEST_RESULTS.md` |

## Decisions so far

- **Stack** (from SRS 5.5.1): Chrome Manifest V3 + React 18 + TypeScript; FastAPI on Python 3.11; PyTorch + Hugging Face Transformers.
- **API contract** — `POST /analyze`, up to 10 items per request:
  - Images are sent as **base64 inside the JSON** (simpler; multipart can replace it later without changing other fields).
  - `item_id` is a **UUID** created by the extension.
  - More than 10 items → **HTTP 422** (request is readable but breaks a rule). Empty request → 400.
  - An image that fails validation gets an item-level `unable_to_analyze` result instead of failing the whole request.
- **SynthID:** plan for `"unavailable"` from day one — Google may not offer a detector API we're allowed to use. The SRS allows this.
- **Code style:** Python is formatted and linted with ruff (`pyproject.toml`), the extension with prettier (`extension/.prettierrc.json`).

## What exists now

**`server/`** (see `server/README.md`)
- `GET /health` and `POST /analyze`, with the calibrated text model, English check, image validation, C2PA verification, a 60 requests/minute rate limit and a 16 MiB body limit.
- pytest tests in `server/tests/` (they use a stand-in for the text model, so no download is needed).

**`extension/`**
- Screen Scan (visible text) and Selected Content (selected text). Text outside 200–5,000 characters is listed as skipped.
- Results in the popup, 15 per page, and "Possible AI" outlines with Open Explanation and Dismiss on the page.
- First-run tutorial, a one-time upload notice, and a Help view.
- Unit tests in `extension/src/*.test.ts` (`npm test`, needs Node 22).

**`ml/`** (see `ml/README.md`)
- Data preparation, training, calibration and one-time test scripts for the text (MAGE) and image (OpenFake) models, with write-ups of each step.

## Not done yet

- SynthID is always `unavailable` (no detector is available to outside apps). C2PA is done: trusted credentials that say an image was made by AI trigger a warning.
- No 403 check on the request `Origin`.
- Share links (Stage 5). Hosting the server (Stage 7): it runs on the user's own computer for now.
- Open items from the SRS/SDD review are listed in `docs/ARCHITECTURE_TODO.md`.

## Note

An unrelated Chrome Web Store extension named **"RealEyesAI"** exists. It is not ours — worth knowing because of the similar name, and possibly worth citing as related work.

*Prepared with help from Claude (Anthropic's AI assistant).*
