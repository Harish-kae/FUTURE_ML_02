# Support Ticket Classification

Future Interns Machine Learning Internship — Task 2.

A Python and Streamlit application that classifies incoming IT support tickets into **category** (8 classes) and **priority** (4 classes) using separate TF-IDF + Logistic Regression pipelines.

## Features

- Dual-model triage for IT support tickets:
  - **Category classification** (8 classes) from ticket `subject + body`.
  - **Priority classification** (4 classes) from ticket `body` only.
- Interactive **Streamlit interface** with three tabs:
  - **Classify a ticket**: enter a subject and/or description, view predicted labels, estimated (uncalibrated) class probabilities, and expandable probability charts.
  - **Dataset analytics**: class distributions from the official **training split only**.
  - **Model details**: saved model configuration and validation-run note.
- Safe handling for **subject-only input**: predicts category without feeding an empty string to the body-only priority model, marks priority as **Unavailable**, and explains that a description is needed.
- Validation and majority-class baseline summaries read directly from saved metadata.
- Defensive artifact loading (`predict` and non-empty `classes_` checks) and metadata consistency checks.
- Working-directory-independent default model paths via `src/paths.py`.
- Reproducible command-line modules for training, evaluation, and single-ticket prediction.

## Dataset

- **Source**: [`shreyabatra6/it-ticket-triage`](https://huggingface.co/datasets/shreyabatra6/it-ticket-triage) on Hugging Face.
- **Official splits** (kept separate; never combined or reshuffled):

| Split | Tickets | Unique `template_id` | Purpose |
| --- | ---: | ---: | --- |
| `train` | 3,218 | 165 | Model fitting and analytics tab |
| `validation` | 374 | 20 | Development checks and saved metadata metrics |
| `test` | 404 | 20 | Final held-out evaluation only |
| **Total** | **3,996** | **205** | |

- **Data characteristics (verified from the cached official dataset)**:
  - All records are **template-generated** (`source == "template"`).
  - Zero missing values, zero empty subjects/bodies, and zero exact duplicate `(subject, body)` pairs within splits.
  - Zero cross-split overlap in `template_id`, `category_text`, or `priority_text`.
  - Exact `subject` strings do repeat across splits (`101` train/validation, `84` train/test, `19` validation/test).
  - **Category labels (8)**: `Access/Accounts`, `Email`, `Hardware`, `Network`, `Other`, `Printer`, `Security`, `Software`.
  - **Priority labels (4)**: `Critical`, `High`, `Low`, `Medium`.

### Why Category Uses `subject + body` While Priority Uses `body` Only

Inspection of the dataset showed literal priority words appearing in ticket subjects:

| Split | `"High"` in subject | `"Low"` in subject | `"Critical"` / `"Medium"` in subject |
| --- | ---: | ---: | ---: |
| `train` | 77 | 83 | 0 |
| `validation` | 12 | 26 | 0 |
| `test` | 12 | 16 | 0 |

Using **body only** for priority prevents the priority classifier from taking shortcuts on subject-line priority words. Because of that design, subject-only input (empty description) produces a category prediction but skips priority prediction rather than running the priority model on an empty string.

## Model Architecture & Hyperparameters

Both classifiers use identical scikit-learn `Pipeline` configurations defined in `src/train.py`:

```python
Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000,
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )),
])
```

- **Category pipeline input**: `subject + " " + body` (trimmed).
- **Priority pipeline input**: `body` only (trimmed).
- **Artifacts** (~1.81 MB total):
  - `models/category_pipeline.joblib` (1,057,381 bytes)
  - `models/priority_pipeline.joblib` (737,589 bytes)
  - `models/model_metadata.json` (11,571 bytes)

## Project Structure

```text
.
├── app.py                        # Streamlit web application
├── models/
│   ├── category_pipeline.joblib  # Saved fitted category pipeline
│   ├── priority_pipeline.joblib  # Saved fitted priority pipeline
│   └── model_metadata.json       # Model config and validation metrics
├── src/
│   ├── __init__.py
│   ├── paths.py                  # Project-root-anchored paths (PROJECT_DIR, MODEL_DIR)
│   ├── data.py                   # Selective Hugging Face split loader & text prep
│   ├── train.py                  # Training script (train + validation only)
│   ├── evaluate.py               # Formatted evaluation & majority-class baselines
│   └── predict.py                # Safe artifact loading & single-ticket prediction
├── tests/
│   └── test_project.py           # Automated unit and smoke tests
├── pyproject.toml                # Pytest configuration
├── requirements.txt              # Pinned runtime dependencies
├── requirements-dev.txt          # Development/test dependencies
├── .gitignore
└── README.md
```

## Installation

Python **3.12.10** is the verified runtime. Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

For runtime only (without `pytest`):

```powershell
python -m pip install -r requirements.txt
```

> **Verification note**: Verified in a fresh Python 3.12 virtual environment (`.venv-clean-test`): runtime dependencies were installed from `requirements.txt`, development dependencies from `requirements-dev.txt`, and the full test suite passed (**`24 passed in 16.18s`**).

## Running the Project

Run commands from the project root using `python -m` so imports resolve cleanly. Default model paths are anchored to `PROJECT_DIR / "models"` via `src/paths.py`, independent of the current working directory.

### Launch the Streamlit app

```powershell
streamlit run app.py
```

### Run the automated test suite

```powershell
python -m pytest -v
```

### Evaluate saved models

Validation split (default — use during development):

```powershell
python -m src.evaluate --split validation
```

Held-out test split (final reporting only — do not use for tuning):

```powershell
python -m src.evaluate --split test
```

### Predict a single ticket from the CLI

```powershell
python -m src.predict
```

### Retrain models (optional)

The repository includes pre-trained artifacts in `models/`, so retraining is not required to run the app or evaluation. If you intentionally want to retrain on the official `train` and `validation` splits (overwriting `models/`):

```powershell
python -m src.train
```

## Verified Evaluation Results

The saved models were evaluated against the official splits without combining splits or tuning on the test set. Majority-class baselines always predict the most frequent training-split label (`Software` for category, `Medium` for priority).

### Validation Split (374 tickets)

Source: `models/model_metadata.json` (verified against cached validation split).

| Task | System | Accuracy | Macro F1 | Weighted F1 |
| --- | --- | ---: | ---: | ---: |
| Category | TF-IDF + Logistic Regression | **95.19%** | **95.49%** | **95.15%** |
| Category | Majority baseline (`Software`) | 17.91% | 3.80% | 5.44% |
| Priority | TF-IDF + Logistic Regression | **69.79%** | **69.13%** | **70.29%** |
| Priority | Majority baseline (`Medium`) | 38.24% | 13.83% | 21.15% |

Validation per-class F1 summary (from `models/model_metadata.json`):
- **Category**: `Printer` `1.0000`, `Email` `0.9730`, `Hardware` `0.9630`, `Other` `0.9630`, `Access/Accounts` `0.9612`, `Software` `0.9437`, `Security` `0.9310`, `Network` `0.9043`.
- **Priority**: `Medium` `0.7422`, `High` `0.7256`, `Critical` `0.6761`, `Low` `0.6214`.

### Held-Out Test Split (404 tickets)

Verified read-only against the cached official test split.

| Task | System | Accuracy | Macro F1 | Weighted F1 |
| --- | --- | ---: | ---: | ---: |
| Category | TF-IDF + Logistic Regression | **93.07%** | **92.11%** | **92.81%** |
| Category | Majority baseline (`Software`) | 17.57% | 3.74% | 5.25% |
| Priority | TF-IDF + Logistic Regression | **68.07%** | **67.92%** | **68.25%** |
| Priority | Majority baseline (`Medium`) | 39.60% | 14.18% | 22.47% |

## Limitations & Responsible Use

- **Priority accuracy is modest (`68.07%` on test)**: Priority predictions are significantly harder than category predictions (`93.07%` on test). Treat all outputs — especially priority — as **triage suggestions requiring human review** before taking action.
- **Uncalibrated class probabilities**: Both classifiers use `LogisticRegression(class_weight="balanced")`. Reported probabilities are estimated, **uncalibrated** class probabilities — not calibrated confidence scores.
- **Subject-only tickets skip priority**: Because the priority pipeline uses the description only, submitting a ticket with no description returns category only and marks priority as unavailable.
- **Template-generated dataset**: All rows in `shreyabatra6/it-ticket-triage` have `source == "template"`. Performance on real-world, noisy, free-form IT tickets may differ materially from the held-out template splits.
- **Analytics tab requires dataset access**: The Dataset Analytics tab loads the official `train` split via Hugging Face `datasets` (online on first run, or from local cache afterward).

## Saved Model Compatibility & Security

- The saved `.joblib` pipelines in `models/` are **required** for `app.py` to classify immediately without retraining.
- They were serialized under **Python 3.12.10**, **`scikit-learn==1.10.0`**, and **`joblib==1.6.0`**. Loading them with a different `scikit-learn` version may emit warnings or fail.
- **Trusted-file warning**: `joblib.load()` uses Python `pickle` deserialization under the hood, which can execute arbitrary code when loading untrusted files. Only load `.joblib` model artifacts that you built yourself or received from a source you explicitly trust.
