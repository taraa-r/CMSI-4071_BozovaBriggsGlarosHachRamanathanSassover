# Architecture To-Do

Changes needed for the code to match the SRS and the SDD architecture. Check items off as they're done.

## 1. Extension permissions

**Files:** `extension/public/manifest.json`
**SRS:** 5.3.1.41 (permission scope)

| | Now | Target |
|---|---|---|
| Required permissions | `activeTab`, `scripting`, `storage` | No change |
| Image origins | `http://*/*` and `https://*/*` as **required** host permissions | Done (required instead of optional; see below) |

- [x] Add `storage` to `permissions`
- [x] Add `http://*/*` and `https://*/*` to `host_permissions` so images on separate image servers can be downloaded

Not applicable while the server runs on the user's own computer (no hosted HTTPS server), so
left out for now: `clipboardWrite` (for share links, not built), an HTTPS server address in
`host_permissions`, and a configurable API address (SRS 5.5.2.2).

Image origins are required host permissions, not optional ones as SRS 5.3.1.41 describes. Chrome
asks for them once, when the extension is installed, so there's no prompt during scans. Without
them, Chrome blocks downloads from image servers that don't allow other sites to read their
files (no `Access-Control-Allow-Origin` header), such as the ones NPR and Oakland Voices use, and
those images were listed as unable to assess. RealEye uses this access only to download images
for a scan.

## 2. Pin Hugging Face model and dataset revisions

**Files:** `ml/text/mage.py`, `ml/text/train_text.py`
**SRS:** 5.3.4.7 (base model record), 5.3.4.11 (dataset and model version), 5.5.1.6 (exact model revisions)

The SDD (6.1.2.31) records these revisions. The code now loads them by commit, so a future change on Hugging Face cannot silently change training. The October 2026 training run predates this change and did not record its revision.

| | Revision (commit) |
|---|---|
| `distilbert/distilroberta-base` | `fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b` |
| `yaful/MAGE` | `342663f0a2b775455c023f5d36a1341ff0ec5402` |

- [x] Pass `revision=` for MAGE in `load_dataset("yaful/MAGE", ...)` (`mage.py`)
- [x] Pass `revision=` to `AutoTokenizer.from_pretrained` and `AutoModelForSequenceClassification.from_pretrained` for the base model (`train_text.py`)
- [x] Record both revisions in `manifest.json` and `metrics.json`

## 3. Save the confusion matrix in evaluation results

**Files:** `ml/text/calibrate.py` (the `metrics` function), `ml/text/evaluate_test.py`
**SRS:** 5.3.4.9 (precision, recall, F1, and a confusion matrix on held-out test data), 5.3.4.10 (class counts)

`metrics()` computes the true/false positive and negative counts but only returns the rates, so `test_results.json` has no confusion matrix.

- [ ] Return `tp`, `fp`, `tn`, `fn` from `metrics()` alongside the rates
- [ ] Print the confusion matrix (actual human/AI × predicted human/AI) in `evaluate_test.py` and save it in `test_results.json`
- [ ] For the current release, recompute it from the saved `test_scores.csv` at the saved cutoff (0.8118), without rerunning the model, so the test set is not used again
