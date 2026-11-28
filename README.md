# Student Feedback Sentiment Analyzer

An end-to-end Natural Language Processing (NLP) and Machine Learning web application that analyzes written student feedback and classifies it into **Positive**, **Neutral**, and **Negative** sentiment categories using TF-IDF feature extraction, supervised learning (**Multinomial Naive Bayes** and **Logistic Regression**), and an interactive **Streamlit** dashboard.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [Features](#features)
- [Technology Stack](#technology-stack)
- [System Architecture & Workflow](#system-architecture--workflow)
- [Dataset Source & Validation](#dataset-source--validation)
- [NLP Preprocessing Methodology](#nlp-preprocessing-methodology)
- [TF-IDF Feature Extraction](#tf-idf-feature-extraction)
- [Model Comparison & Evaluation](#model-comparison--evaluation)
- [Visualizations](#visualizations)
- [Installation & Setup](#installation--setup)
- [Reproducing Training & Running the App](#reproducing-training--running-the-app)
- [Project Structure](#project-structure)
- [Limitations](#limitations)
- [Future Scope](#future-scope)

---

## Project Overview

Higher education institutions collect large volumes of open-ended student feedback across teaching quality, course content, lab facilities, and assessments. Manually reviewing hundreds or thousands of comments is time-consuming and prone to inconsistency. **Student Feedback Sentiment Analyzer** provides an automated, reproducible, and transparent classification pipeline paired with an interactive Streamlit interface for single-comment inspection and bulk CSV analysis.

---

## Problem Statement

Given free-text student feedback comments (often short, informal, and containing negation or spelling variations), automatically classify each comment into one of three sentiment classes—`Positive`, `Neutral`, or `Negative`—without data leakage, while preserving minority-class (`Neutral`) visibility and exposing honest model-estimated probabilities.

---

## Objectives

1. Acquire, validate, and deduplicate a genuine labeled student feedback dataset before train/test splitting.
2. Build a reusable, negation-preserving NLP preprocessing transformer compatible with Scikit-learn pipelines.
3. Compare **Multinomial Naive Bayes** and **Logistic Regression** using TF-IDF features and training-only stratified cross-validation.
4. Perform one controlled hyperparameter tuning cycle optimizing **Macro F1-score**, evaluate once on an untouched test split, and persist the winning pipeline via Joblib.
5. Deliver a modular Streamlit application supporting dashboard analytics, single-feedback analysis, encoding-safe bulk CSV processing, downloadable annotated CSVs, and transparent model performance reporting.

---

## Features

- **Analytics Dashboard**: Displays total analyzed feedback, sentiment counts, percentages, and interactive Plotly bar and donut charts.
- **Individual Feedback Analysis**: Real-time single-comment prediction with sample quick-load buttons, predicted sentiment badge, and model-estimated probability breakdown.
- **Bulk CSV Analysis**: Safe multi-encoding CSV ingestion (`utf-8`, `utf-8-sig`, `cp1252`, `latin1`), dynamic column selection, empty-row handling, filterable results table, distribution charts, and downloadable annotated CSV export.
- **Model Performance Explorer**: Displays actual saved evaluation metrics, baseline vs. tuned CV & test comparisons, confusion matrix heatmap, per-class classification report, and test-set error analysis.
- **Leakage-Free Pipeline**: Preprocessing and TF-IDF vectorization live inside a single Scikit-learn `Pipeline` fitted exclusively on training folds.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Language** | Python 3 |
| **Data & Numerics** | Pandas, NumPy |
| **NLP & ML** | Scikit-learn (`Pipeline`, `TfidfVectorizer`, `MultinomialNB`, `LogisticRegression`, `GridSearchCV`), NLTK |
| **Model Persistence** | Joblib |
| **Visualization** | Plotly, Matplotlib |
| **Web Application** | Streamlit |
| **Testing** | Pytest |

---

## System Architecture & Workflow

The codebase separates data validation (`src/utils.py`), NLP preprocessing (`src/preprocessing.py`), training and controlled tuning (`src/train.py`), metric/plot generation (`src/evaluation.py`), inference (`src/predict.py`), and UI presentation (`app.py`).

```mermaid
flowchart LR
    A["Raw Student Feedback CSV<br/>(1,086 rows, cp1252)"] --> B["Validation & Deduplication<br/>(src/utils.py)"]
    B --> C["Clean Dataset<br/>(1,061 unique rows)"]
    C --> D["Stratified 80/20 Split<br/>(Train: 848 | Test: 213)"]
    D --> E["Scikit-learn Pipeline<br/>TextPreprocessor + TF-IDF"]
    E --> F["5-Fold Stratified CV<br/>MultinomialNB vs LogisticRegression"]
    F --> G["Selected Pipeline<br/>(Logistic Regression, Tuned)"]
    G --> H["Single Untouched Test Eval<br/>(reports/ & evaluation_summary.json)"]
    G --> I["Persisted Artifact<br/>(models/final_model.joblib)"]
    I --> J["Streamlit Web App<br/>(app.py)"]
```

---

## Dataset Source & Validation

- **Source Repository**: [mbalvi/student_feedback_data](https://github.com/mbalvi/student_feedback_data) (`Student_Feedback.csv`)
- **License**: GNU General Public License v3.0 (GPL-3.0)
- **Domain**: Higher Education Institute (HEI) student comments covering teachers, methodology, subject knowledge, course content, attitude, and classroom environment.
- **Raw Encoding**: `cp1252` (contains Windows non-breaking space bytes `0xa0`).
- **Original Columns & Label Mapping**: `comments` (text) and `sentiments` (`1` → `Positive`, `0` → `Negative`, `2` → `Neutral`).

### Data Quality Audit (`reports/data_validation_report.json`)

| Validation Check | Measured Result |
| :--- | :--- |
| Raw rows | 1,086 |
| Missing text / missing label rows | 0 / 0 |
| Empty feedback rows | 0 |
| Invalid label rows | 0 |
| Conflicting-label duplicate rows removed | 2 (`"You taught us very well"` labeled Negative vs. `"you taught us very well"` labeled Positive) |
| Normalized text duplicates removed | 23 |
| **Clean unique rows** | **1,061** |
| Text length (words) | Min: 1, Median: 7.0, Mean: 7.57, Max: 31 |

### Cleaned Class Distribution & Train/Test Split

| Sentiment Class | Clean Count | Clean Share (%) | Train Split (80%) | Test Split (20%) |
| :--- | ---: | ---: | ---: | ---: |
| **Positive** | 548 | 51.65% | 438 | 110 |
| **Negative** | 414 | 39.02% | 331 | 83 |
| **Neutral** | 99 | 9.33% | 79 | 20 |
| **Total** | **1,061** | **100.00%** | **848** | **213** |

All exact and case/whitespace-normalized duplicates were removed **before** splitting (`random_state=42`, stratified) to eliminate train/test data leakage.

---

## NLP Preprocessing Methodology

Implemented in `src/preprocessing.py` via `clean_text()` and the Scikit-learn compatible `TextPreprocessor` transformer:

1. **Missing & Empty Input Handling**: Safely converts `None`, `NaN`, or whitespace-only entries to `""`.
2. **Unicode & HTML Normalization**: Applies NFKC Unicode normalization, unescapes HTML entities, strips HTML tags (`<...>`), and removes URLs (`http://...`, `https://...`, `www....`).
3. **Lowercase Normalization**: Normalizes casing consistently across training and inference.
4. **Negation-Preserving Contraction Expansion**: Expands contractions such as `don't` → `do not`, `can't` → `cannot`, and `won't` → `will not` so negation tokens remain intact.
5. **Punctuation & Whitespace Cleanup**: Replaces non-alphabetic symbols with spaces and collapses repeated whitespace.
6. **Stopword Validation**: Optional stopword removal (with negation words `no`, `not`, `nor`, `never`, `neither`, `cannot`, `without`, etc. explicitly preserved) was evaluated during 5-fold cross-validation (`remove_stopwords` in `[False, True]`). Both tuned models performed better with `remove_stopwords=False`, as short 7-word comments rely on auxiliary and function words for sentiment nuance.

---

## TF-IDF Feature Extraction

**Term Frequency–Inverse Document Frequency (TF-IDF)** transforms cleaned text into numerical feature weights by scaling term frequency within a comment against how rarely that term appears across the training corpus.

- Fitted **only** on training folds inside the Scikit-learn `Pipeline` (`TfidfVectorizer`), preventing vocabulary and IDF statistics from leaking from validation or test sets.
- Controlled grid options evaluated in cross-validation: `ngram_range` in `[(1, 1), (1, 2)]`, `min_df` in `[1, 2]`, `max_df=0.95`, `max_features=3000`, and `sublinear_tf` in `[True, False]`.
- Final selected Logistic Regression pipeline uses unigrams (`ngram_range=(1, 1)`), `min_df=1`, `max_df=0.95`, `sublinear_tf=False`, yielding a vocabulary of **1,273 terms**.

---

## Model Comparison & Evaluation

Following a strict 5-phase benchmark protocol (`src/train.py`):
- **Phase 1**: Baseline `MultinomialNB` and `LogisticRegression` evaluated with 5-fold stratified CV on the 848 training samples.
- **Phase 2**: One controlled `GridSearchCV` cycle on training data only optimizing `f1_macro`.
- **Phase 3**: Selection based strictly on 5-fold training CV **Macro F1-score** (`0.6201` for Logistic Regression vs. `0.5683` for Multinomial Naive Bayes).
- **Phase 4–5**: Single evaluation on the untouched 213-sample test set and persistence of `models/final_model.joblib`.

### Model Comparison Table (`reports/model_comparison.csv`)

| Model | Stage | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Neutral Recall (Test) | Selected |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Multinomial Naive Bayes (Baseline) | Phase 1 - Train CV | 0.6958 | 0.4649 | 0.5004 | 0.4782 | 0.6576 | — | No |
| Logistic Regression (Baseline) | Phase 1 - Train CV | 0.7217 | 0.7179 | 0.5401 | 0.5403 | 0.6916 | — | No |
| Multinomial Naive Bayes (Tuned) | Phase 2 - Train CV | 0.6946 | 0.6834 | 0.5526 | 0.5683 | 0.6787 | — | No |
| Logistic Regression (Tuned) | Phase 2 - Train CV | 0.7146 | 0.6227 | 0.6214 | 0.6201 | 0.7144 | — | **Yes** |
| Multinomial Naive Bayes (Tuned) | Phase 4 - Test Set | 0.6573 | 0.5166 | 0.5018 | 0.5024 | 0.6418 | 0.1000 | No |
| **Logistic Regression (Tuned)** | **Phase 4 - Test Set** | **0.6479** | **0.5489** | **0.5503** | **0.5472** | **0.6517** | **0.3000** | **Yes** |

**Best Hyperparameters (Selected Logistic Regression)**: `C=5.0`, `class_weight='balanced'`, `remove_stopwords=False`, `ngram_range=(1, 1)`, `min_df=1`, `sublinear_tf=False`.  
**Runner-Up (Multinomial Naive Bayes)**: `alpha=0.1`, `remove_stopwords=False`, `ngram_range=(1, 2)`, `min_df=2`, `sublinear_tf=True`.

### Final Test-Set Per-Class Report (`reports/classification_report.csv`)

| Class | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| **Positive** | 0.6983 | 0.7364 | 0.7168 | 110 |
| **Neutral** | 0.2400 | 0.3000 | 0.2667 | 20 |
| **Negative** | 0.7083 | 0.6145 | 0.6581 | 83 |
| **Macro Avg** | **0.5489** | **0.5503** | **0.5472** | **213** |
| **Weighted Avg** | **0.6592** | **0.6479** | **0.6517** | **213** |
| **Accuracy** | — | — | **0.6479** | **213** |

---

## Visualizations

| Confusion Matrix (Untouched Test Set) | Cleaned Dataset Class Distribution |
| :---: | :---: |
| ![Confusion Matrix](reports/confusion_matrix.png) | ![Class Distribution](reports/class_distribution.png) |

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/aryan-gaikwad30/student-feedback-sentiment-analyzer.git
cd student-feedback-sentiment-analyzer
```

### 2. Create and Activate a Virtual Environment

```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

*(Optional)* Download the NLTK stopwords corpus for NLTK-backed stopword lookup (a deterministic fallback list is also built in):

```bash
python -c "import nltk; nltk.download('stopwords')"
```

---

## Reproducing Training & Running the App

### 1. Validate & Clean the Dataset

```bash
python -m src.utils
```

### 2. Reproduce Model Training & Evaluation

```bash
python -m src.train
```

This regenerates `models/final_model.joblib` and all metrics/plots inside `reports/`.

### 3. Run Automated Tests

```bash
python -m pytest -v
```

### 4. Launch the Streamlit Application

```bash
python -m streamlit run app.py
```

---

## Project Structure

```text
student-feedback-sentiment-analyzer/
│
├── .streamlit/
│   └── config.toml                 # Clean light/indigo Streamlit theme
├── app.py                          # Multi-section Streamlit dashboard application
├── requirements.txt                # Project Python dependencies
├── README.md                       # Project documentation
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── utils.py                    # Safe CSV I/O, dataset download & validation
│   ├── preprocessing.py            # Negation-preserving NLP TextPreprocessor
│   ├── train.py                    # Stratified split, CV tuning, model selection & persistence
│   ├── evaluation.py               # Metrics, classification report CSV & Matplotlib charts
│   └── predict.py                  # Single-text & batch CSV prediction pipeline
│
├── models/
│   └── final_model.joblib          # Persisted winning Scikit-learn Pipeline
│
├── data/
│   ├── raw/
│   │   ├── DATASET_INFO.md
│   │   └── student_feedback_raw.csv
│   └── processed/
│       └── student_feedback_clean.csv
│
├── reports/
│   ├── classification_report.csv
│   ├── class_distribution.png
│   ├── confusion_matrix.png
│   ├── data_validation_report.json
│   ├── evaluation_summary.json
│   ├── model_comparison.csv
│   └── test_predictions.csv
│
├── tests/
│   ├── test_app_smoke.py           # Streamlit AppTest navigation & UI smoke test
│   ├── test_csv_processing.py      # Encoding fallback, validation & batch CSV tests
│   ├── test_prediction.py          # Model loading & 3-class single prediction tests
│   └── test_preprocessing.py       # Text cleaning, URL/HTML & negation preservation tests
│
└── assets/
```

---

## Limitations

1. **Class Imbalance & Small Neutral Sample Size**: The cleaned dataset contains only 99 `Neutral` records (9.33%, with 20 in the test set), yielding a 5.54× max-to-min class imbalance. Although `class_weight='balanced'` tripled Neutral recall compared to Naive Bayes (`0.30` vs. `0.10`), Neutral F1 remains low (`0.2667`).
2. **Short & Noisy Free-Text Comments**: Comments average 7.57 words (median 7) and contain spelling errors (e.g., `teahcer`, `diffcult`, `theortical`) that can cause out-of-vocabulary misses in word-level TF-IDF.
3. **Subjective Annotation Overlap**: Constructive suggestions such as *"teachers should avoid favouritism"* and *"One should not be biasd on gender basis"* are split between `Negative` and `Neutral` in the source dataset, creating genuine boundary ambiguity.
4. **Probability Calibration Note**: Reported confidence scores are model-estimated class probabilities (`predict_proba`) from a linear TF-IDF classifier and should not be interpreted as guaranteed certainty.

---

## Future Scope

- Collect and annotate additional `Neutral` and constructive-feedback samples to reduce class imbalance.
- Add character n-gram TF-IDF features or spell-normalization experiments to handle noisy student typos.
- Introduce aspect-based feedback tagging (e.g., *Teaching*, *Curriculum*, *Labs*, *Assessment*).
- Support multi-semester trend comparison across courses and departments.
