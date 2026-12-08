# ML (Evaluation CSC)

Dataset preparation, fine-tuning, and held-out evaluation for the text and image classifiers.
Python 3.11, PyTorch 2.6, Hugging Face Transformers 4.49 (see SRS 5.5.1).

Run every script from this `ml` folder. Each script's docstring (top of the file) says what it does,
what it needs, and its options. Datasets go in `ml/data/` and models in `ml/models/`; neither is in git.

## Setup

```
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

On Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`. Training needs a GPU; the
`COLAB.md` files explain how to run it on Google Colab.

## Text model (MAGE dataset)

Run in this order. The test set is used only in the last step.

| Step | Script | What it does |
|---|---|---|
| 1 | `text/explore_mage.py` | Looks at MAGE before training: size, label balance, lengths, duplicates |
| 2 | `text/prepare_data.py` | Builds the cleaned, balanced train / validation / test files in `data/text/` |
| 3 | `text/train_text.py` | Fine-tunes the model on train, checks it on validation |
| 4 | `text/analyze_errors.py` | Shows what the model gets wrong on validation |
| 5 | `text/calibrate.py` | Calibrates the scores and picks the AI cutoff; saves `calibration.json` |
| 6 | `text/evaluate_test.py` | Scores the test set once, for the final numbers (SRS 5.4.8, 5.4.20) |

`text/mage.py` holds the loading and cleaning code the other text scripts share.

The server loads the model folder from step 3 together with its `calibration.json` from step 5
(see `server/README.md`).

## Image model (OpenFake dataset)

| Step | Script | What it does |
|---|---|---|
| 1 | `image/explore_openfake.py` | Looks at OpenFake: real vs AI counts, generators, file shortcuts |
| 2 | `image/prepare_data.py` | Builds balanced train / validation / test images with the shortcuts removed |
| 3 | `image/check_shortcuts.py` | Checks that no file property (format, size, ...) alone tells real from AI |
| 4 | `image/label_styles.py` | Labels each image's style (photo, illustration, ...) and matches styles between real and AI |
| 5 | `image/extract_features.py` | Turns each image into CLIP features once, so training is fast |
| 6 | `image/train_clip.py` | Trains the small classifier on top of the CLIP features |
| 7 | `image/analyze_errors.py` | Shows what the model gets wrong on validation |
| 8 | `image/calibrate.py` | Calibrates the scores and picks the AI cutoff; saves `calibration.json` |
| 9 | `image/evaluate_test.py` | Scores the test set once, for the final numbers (SRS 5.4.9, 5.4.21) |

Shared code: `image/openfake.py` (reads OpenFake from Hugging Face) and `image/preprocess.py`
(the one way every image is prepared, for training and for real use).

The server uses the image model `clip-mlp-20261113-0104` (`server/app/image_classifier.py`), with a
copy of the `normalize_image` settings in `server/app/image_preprocess.py`. If `preprocess.py` changes,
that copy must change too.

## Write-ups

Each of `text/` and `image/` has:

- `DATASETS.md`: where the data comes from and how it is split and balanced
- `COLAB.md`: how to run training on Google Colab
- `INITIAL_TRAINING_RESULTS.md`: results of the first training runs
- `ERROR_ANALYSIS.md`: what the models got wrong and what was changed because of it

`image/FINAL_TEST_RESULTS.md` has the image model's test set results.
