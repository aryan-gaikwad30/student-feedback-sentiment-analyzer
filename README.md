# Student Feedback Sentiment Analyzer

![Python](https://img.shields.io/badge/Python-3.12%2B%20(Tested%203.14.6)-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.0-orange?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67.0-FF4B4B?logo=streamlit&logoColor=white)

An academic minor project that analyzes written student feedback and classifies each comment into **Positive**, **Negative**, or **Neutral** using TF-IDF features, Multinomial Naive Bayes, Logistic Regression, and a Streamlit dashboard.

---

## Why I Built This

At the end of a semester, faculty and departments end up with hundreds of short open-ended comments from course feedback forms. Reading through all of them manually makes it hard to quickly spot recurring issues or measure overall student sentiment.

This project automates that workflow using classical NLP and supervised Machine Learning (without heavy deep learning or external LLM APIs):

- **Dashboard**: Overall Positive / Negative / Neutral counts, percentages, and interactive Plotly charts.
- **Individual Feedback Analysis**: Paste any single comment to see its predicted sentiment and model-estimated class probabilities.
- **Bulk CSV Analysis**: Upload a feedback CSV (handles UTF-8, CP1252, and Latin-1 encodings), pick the text column, filter results, and download the labeled CSV.
- **Model Performance**: View cross-validation vs. test-set comparisons, confusion matrix, per-class metrics, and misclassified examples from the saved evaluation reports.

---

## Dataset & Data Cleaning Notes

The dataset comes from [`mbalvi/student_feedback_data`](https://github.com/mbalvi/student_feedback_data) (`Student_Feedback.csv`, licensed under **GPL-3.0**), which contains real Higher Education Institute (HEI) student comments on teaching style, subject knowledge, course content, labs, and assessments.

While inspecting and validating the raw file (`src/utils.py`), I ran into a few real-world data issues that had to be fixed before training:

1. **Encoding quirk**: The raw CSV is encoded in `cp1252` (contains Windows non-breaking space bytes `0xa0` that crash a naive `utf-8` read), so I added automatic encoding fallback in `read_csv_safe()`.
2. **Duplicate entries**: Some comments appeared multiple times (for example, `"teahcer must take lectures as per time table"` appeared 6 times), which would have leaked across train and test splits if not removed first.
3. **Conflicting labels**: `"You taught us very well"` appeared labeled as `0` (Negative) while `"you taught us very well"` was labeled `1` (Positive). Both conflicting rows were dropped programmatically.

After cleaning:
- **Raw rows**: 1,086 → **Clean unique rows**: **1,061**
- **Positive**: 548 (`51.65%`) | **Negative**: 414 (`39.02%`) | **Neutral**: 99 (`9.33%`)
- **Comment length**: 1 to 31 words (median 7 words, mean 7.57 words)
- **Train / Test split**: Stratified 80/20 split (`random_state=42`) → **848 train** / **213 untouched test**

![Dataset Class Distribution](reports/class_distribution.png)

---

## How the Pipeline Works

```mermaid
flowchart LR
    A["Raw CSV (1,086 rows, cp1252)"] --> B["Clean & Deduplicate (1,061 rows)"]
    B --> C["Stratified 80/20 Split (848 Train / 213 Test)"]
    C --> D["TextPreprocessor + TF-IDF Pipeline"]
    D --> E["5-Fold Train CV: Naive Bayes vs Logistic Regression"]
    E --> F["Select Best Model by Macro F1"]
    F --> G["Evaluate Once on Test Set + Save Model & Reports"]
    G --> H["Streamlit App (Single Text & Bulk CSV)"]
```

### Preprocessing (`src/preprocessing.py`)
Everything runs inside a Scikit-learn `Pipeline` so training and inference use the exact same steps with zero data leakage:
- Lowercasing, Unicode `NFKC` normalization, HTML tag & URL removal, and whitespace cleanup.
- Expanding negation contractions (`don't` → `do not`, `can't` → `cannot`) before stripping punctuation so negations aren't lost.
- Testing optional stopword removal (keeping negation words like `not`, `no`, `never`, `cannot`, `without`) during cross-validation. Keeping all words actually scored higher on these short 7-word comments, so `remove_stopwords=False` was kept in the final pipeline.

### Feature Extraction & Models (`src/train.py`)
- **TF-IDF (`TfidfVectorizer`)**: Fitted strictly on training folds (`max_features=3000`, `max_df=0.95`). The final tuned vocabulary has **1,273** terms.
- **Models Compared**:
  - **Multinomial Naive Bayes** (tuned `alpha` in `[0.1, 0.5, 1.0, 2.0]`)
  - **Logistic Regression** (tuned `C` in `[0.25, 0.5, 1.0, 2.0, 5.0]` and `class_weight` in `[None, "balanced"]`)
- **Optimization Rule**: Ran one 5-fold stratified `GridSearchCV` cycle on the 848 training rows optimizing **Macro F1-score**, picked the winner from CV, and evaluated once on the untouched 213-row test split.

---

## Model Comparison & Evaluation Results

| Model | Stage | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Neutral Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Multinomial Naive Bayes (Baseline) | Train 5-Fold CV | 0.6958 | 0.4649 | 0.5004 | 0.4782 | 0.6576 | — |
| Logistic Regression (Baseline) | Train 5-Fold CV | 0.7217 | 0.7179 | 0.5401 | 0.5403 | 0.6916 | — |
| Multinomial Naive Bayes (Tuned) | Train 5-Fold CV | 0.6946 | 0.6834 | 0.5526 | 0.5683 | 0.6787 | — |
| **Logistic Regression (Tuned)** | **Train 5-Fold CV** | **0.7146** | **0.6227** | **0.6214** | **0.6201** | **0.7144** | — |
| Multinomial Naive Bayes (Tuned) | Untouched Test Set | 0.6573 | 0.5166 | 0.5018 | 0.5024 | 0.6418 | 0.1000 |
| **Logistic Regression (Tuned)** | **Untouched Test Set** | **0.6479** | **0.5489** | **0.5503** | **0.5472** | **0.6517** | **0.3000** |

**Why Logistic Regression was selected**: It scored higher on training CV Macro F1 (`0.6201` vs. `0.5683`) and on the test set Macro F1 (`0.5472` vs. `0.5024`). Even though Naive Bayes had ~1% higher raw test accuracy (`0.6573` vs. `0.6479`), it only caught **2 out of 20** Neutral comments (`0.10` recall), whereas balanced Logistic Regression caught **6 out of 20** (`0.30` recall).

### Per-Class Test Metrics — Logistic Regression (`C=5.0`, `class_weight="balanced"`)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Positive | 0.6983 | 0.7364 | 0.7168 | 110 |
| Neutral | 0.2400 | 0.3000 | 0.2667 | 20 |
| Negative | 0.7083 | 0.6145 | 0.6581 | 83 |
| **Macro Avg** | **0.5489** | **0.5503** | **0.5472** | **213** |
| **Weighted Avg** | **0.6592** | **0.6479** | **0.6517** | **213** |

![Confusion Matrix](reports/confusion_matrix.png)

---

## App Views (`app.py`)

- **Dashboard**: Shows KPI summary cards (total comments, Positive/Negative/Neutral counts & percentages), Plotly bar and donut charts, and a toggle between the validated dataset and the current session's uploaded CSV results.
- **Individual Feedback Analysis**: Lets you test a single comment (or load sample Positive/Negative/Neutral examples) and view the predicted class alongside model-estimated class probabilities.
- **Bulk CSV Analysis**: Accepts CSV uploads with automatic `utf-8` / `cp1252` / `latin1` detection, lets you pick the feedback column, preserves empty rows as `Skipped (Empty)`, and exports `analyzed_student_feedback.csv`.
- **Model Performance**: Displays the saved CV and test-set comparison tables, confusion matrix heatmap, per-class metrics, and misclassified test samples.
- **About Project**: Summarizes the methodology, dataset caveats, and future improvements.

---

## Setup & Usage

### 1. Clone and create a virtual environment
```bash
git clone https://github.com/aryan-gaikwad30/student-feedback-sentiment-analyzer.git
cd student-feedback-sentiment-analyzer

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Launch the Streamlit app
```bash
streamlit run app.py
```

### 3. (Optional) Reproduce data validation, training, and tests
```bash
# Re-download and validate the dataset
python -m src.utils

# Retrain models, run 5-fold CV, evaluate on test split, and regenerate reports/ + models/
python -m src.train

# Run all 15 automated tests
python -m pytest -v
```

---

## Project Structure

```text
student-feedback-sentiment-analyzer/
├── .github/workflows/tests.yml         # CI test workflow on push & pull requests
├── .streamlit/config.toml              # Streamlit UI theme configuration
├── app.py                              # Streamlit UI (5 sections)
├── requirements.txt                    # Pinned tested dependencies
├── README.md
├── src/
│   ├── utils.py                        # Safe CSV reader, dataset download & validation
│   ├── preprocessing.py                # TextPreprocessor & negation-safe cleaning
│   ├── evaluation.py                   # Classification metrics & Matplotlib plots
│   ├── train.py                        # Training, 5-fold CV tuning, evaluation, saving
│   └── predict.py                      # Single & batch CSV prediction helpers
├── models/
│   └── final_model.joblib              # Saved tuned Logistic Regression pipeline
├── data/
│   ├── raw/
│   │   ├── DATASET_INFO.md             # Provenance, modifications & attribution
│   │   ├── LICENSE                     # Upstream GPL-3.0 license text
│   │   └── student_feedback_raw.csv    # Raw HEI feedback CSV (1,086 rows)
│   └── processed/
│       └── student_feedback_clean.csv  # Cleaned dataset (1,061 rows)
├── reports/                            # Saved CV/test metrics, confusion matrix, error log
├── tests/                              # Unit tests + Streamlit AppTest smoke test
└── assets/                             # Static assets directory
```

---

## Tech Stack & Tested Versions

Tested on **Python 3.14.6** (requires Python 3.12+ for `numpy==2.5.2`, pinned in `requirements.txt` for reproducibility with `models/final_model.joblib`):

- `pandas==3.0.5`, `numpy==2.5.2`
- `scikit-learn==1.9.0`, `nltk==3.10.4`, `joblib==1.5.3`
- `streamlit==1.67.0`, `plotly==7.2.0`, `matplotlib==3.11.1`
- `pytest==9.1.1` (automated CI runs via `.github/workflows/tests.yml` on every push and pull request)

---

## License & Dataset Attribution

- **Dataset Attribution**: The raw dataset (`data/raw/student_feedback_raw.csv`) is sourced from [`mbalvi/student_feedback_data`](https://github.com/mbalvi/student_feedback_data) (`Student_Feedback.csv`), licensed under the **GNU General Public License v3.0 (GPL-3.0)**.
- **License Preservation & Modifications**: The upstream GPL-3.0 license is preserved in [`data/raw/LICENSE`](data/raw/LICENSE), and all preprocessing/deduplication modifications made to produce `data/processed/student_feedback_clean.csv` are documented in [`data/raw/DATASET_INFO.md`](data/raw/DATASET_INFO.md). In accordance with GPL-3.0 copyleft requirements for redistributing and deriving from the dataset, this repository's data artifacts remain subject to GPL-3.0 terms.

---

## Limitations & Future Scope

**Current limitations:**
- **Small & imbalanced Neutral class**: With only 99 Neutral comments total (20 in the test set), Neutral F1 (`0.2667`) is noticeably weaker than Positive (`0.7168`) and Negative (`0.6581`).
- **Typos & short comments**: Real student forms contain spelling errors (`teahcer`, `diffcult`, `sldies`) and very short phrases where bag-of-words TF-IDF cannot match misspelled words to known stems.
- **Ambiguous constructive feedback**: Suggestions like *"teacher should avoid favouritism"* appear under both Negative and Neutral in the original dataset.

**Ideas for future improvements:**
- Collect more labeled Neutral student comments to balance the three classes.
- Add aspect classification (e.g., Teaching, Labs, Syllabus, Grading) alongside sentiment.
- Add semester-over-semester trend comparisons for uploaded department CSVs.
