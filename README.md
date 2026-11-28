# Student Feedback Sentiment Analyzer

An end-to-end Natural Language Processing (NLP) and supervised Machine Learning web application that classifies written student feedback into **Positive**, **Negative**, and **Neutral** sentiment categories using TF-IDF feature extraction, Multinomial Naive Bayes, Logistic Regression, and an interactive Streamlit dashboard.

---

## Project Overview

Educational institutions collect hundreds to thousands of open-ended student feedback responses every semester covering teaching methodology, course content, assessments, laboratory work, and classroom environment. Manually reading and categorizing these responses is slow, inconsistent, and difficult to summarize across cohorts.

**Student Feedback Sentiment Analyzer** automates feedback classification with a transparent, leakage-free Scikit-learn pipeline (`TextPreprocessor` -> `TfidfVectorizer` -> Classifier), reproducible model benchmarking, and an interactive Streamlit interface supporting single-comment analysis, bulk CSV batch processing, interactive Plotly visualizations, and downloadable annotated CSV exports.

---

## Problem Statement

Given raw, short, and often noisy written student feedback in English, automatically classify each comment into one of three sentiment polarities—**Positive**, **Negative**, or **Neutral**—while:
- Preserving negation cues (e.g., `"not"`, `"never"`, `"no"`, `"don't"`) that flip polarity.
- Preventing train/test data leakage caused by duplicate feedback records and preprocessing fit skew.
- Handling real-world class imbalance fairly (where Neutral feedback is the minority class).

---

## Objectives

1. Acquire, validate, deduplicate, and normalize a genuine three-class student feedback dataset.
2. Build a reusable, Scikit-learn compatible NLP preprocessing pipeline shared identically across training and inference.
3. Compare **Multinomial Naive Bayes** and **Logistic Regression** using TF-IDF features and one controlled 5-fold stratified cross-validation cycle on training data only.
4. Select the best generalizable model based on **Macro F1-score**, minority-class recall, and overall accuracy, then validate it once on an untouched 20% test split.
5. Deliver a modular, tested Streamlit application supporting individual feedback analysis, bulk CSV analysis, model evaluation inspection, and CSV export.

---

## Key Features

- **Dashboard**: KPI cards (total analyzed feedback, Positive/Negative/Neutral counts and percentages), interactive Plotly bar & donut distribution charts, and active model snapshot. Supports switching between the validated dataset and the current session's latest bulk CSV analysis.
- **Individual Feedback Analysis**: Live text input with quick sample loaders, sentiment prediction badge, model-estimated confidence score, and per-class probability horizontal bar chart.
- **Bulk CSV Analysis**: Multi-encoding CSV upload (`utf-8`, `utf-8-sig`, `cp1252`, `latin1`), feedback column selection, safe handling of empty/missing rows, batch vectorized inference, sentiment filtering, distribution charts, and downloadable annotated CSV (`analyzed_student_feedback.csv`).
- **Model Performance**: Persisted evaluation reports showing 5-fold CV vs. untouched test-set comparisons, interactive confusion matrix heatmap, per-class precision/recall/F1 table, tuned hyperparameters, and actual vs. predicted error analysis.
- **About Project**: Methodology, tech stack, dataset provenance, honest limitations, and future scope.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Language** | Python 3 |
| **Data Processing** | Pandas, NumPy |
| **NLP & Machine Learning** | Scikit-learn (`Pipeline`, `TfidfVectorizer`, `MultinomialNB`, `LogisticRegression`, `GridSearchCV`), NLTK |
| **Model Persistence** | Joblib |
| **Visualization** | Plotly, Matplotlib |
| **Web Interface** | Streamlit |
| **Automated Testing** | Pytest, Streamlit `AppTest` |

---

## System Architecture

```text
Raw Student Feedback CSV / User Input
                 │
                 ▼
┌─────────────────────────────────────────┐
│  Validation & Safe CSV Loader           │  (src/utils.py)
│  - Encoding fallback (utf-8/cp1252)     │
│  - Deduplication & conflict removal     │
└────────────────┬────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────┐
│  Scikit-learn Pipeline (Leakage-Free)   │  (models/final_model.joblib)
│  1. TextPreprocessor (src/preprocessing)│
│  2. TfidfVectorizer                     │
│  3. LogisticRegression (Tuned)          │
└────────────────┬────────────────────────┘
                 │
       ┌─────────┴─────────┐
       ▼                   ▼
 Single Prediction    Batch CSV Prediction  (src/predict.py)
       │                   │
       └─────────┬─────────┘
                 ▼
┌─────────────────────────────────────────┐
│  Streamlit Multi-Section Dashboard      │  (app.py)
│  - KPIs, Plotly Charts, CSV Export      │
│  - Persisted Model & Evaluation Reports │
└─────────────────────────────────────────┘
```

---

## Workflow Diagram

```mermaid
flowchart LR
    A["Raw Dataset<br/>(1,086 rows, cp1252)"] --> B["Validation & Deduplication<br/>(1,061 clean unique rows)"]
    B --> C["Stratified 80/20 Split<br/>(848 Train / 213 Test)"]
    C --> D["Phase 1: Baseline 5-Fold CV<br/>(NB & Logistic Regression)"]
    D --> E["Phase 2: Controlled GridSearchCV<br/>(Train Only, Macro F1)"]
    E --> F["Phase 3: Model Selection<br/>(Logistic Regression Tuned)"]
    F --> G["Phase 4: Single Untouched<br/>Test-Set Evaluation"]
    G --> H["Phase 5: Save Pipeline & Reports<br/>(final_model.joblib + reports/)"]
    H --> I["Streamlit App Inference<br/>(Single Text & Bulk CSV)"]
```

---

## Dataset Source and Description

- **Source Repository**: [`mbalvi/student_feedback_data`](https://github.com/mbalvi/student_feedback_data) (`Student_Feedback.csv`)
- **License**: GNU General Public License v3.0 (GPL-3.0)
- **Domain**: Higher Education Institute (HEI) student feedback covering teaching methodology, technical knowledge, course content, attitude, assessment, and classroom environment.
- **Raw Encoding & Schema**: `cp1252`, columns `comments` (text) and `sentiments` (`1` = Positive, `0` = Negative, `2` = Neutral).
- **Data Validation & Leakage Mitigation**:
  - Raw records: **1,086** (`Positive`: 551, `Negative`: 436, `Neutral`: 99).
  - Missing text/label rows: **0**; Empty feedback entries: **0**; Invalid labels: **0**.
  - Conflicting-label duplicates removed: **2** (`"You taught us very well"` labeled Negative vs. `"you taught us very well"` labeled Positive).
  - Case/whitespace-normalized duplicates removed: **23**.
  - Clean unique records: **1,061** (median length: 7 words, mean: 7.57 words, range: 1–31 words).

| Sentiment | Clean Count | Percentage | Train Split (80%) | Test Split (20%) |
| :--- | :---: | :---: | :---: | :---: |
| **Positive** | 548 | 51.65% | 438 | 110 |
| **Negative** | 414 | 39.02% | 331 | 83 |
| **Neutral** | 99 | 9.33% | 79 | 20 |
| **Total** | **1,061** | **100.00%** | **848** | **213** |

![Dataset Class Distribution](reports/class_distribution.png)

---

## NLP Preprocessing Methodology

Implemented in `src/preprocessing.py` via `clean_text` and the Scikit-learn `TextPreprocessor` transformer:

1. **Missing & Empty Handling**: Safely converts `None`, `NaN`, and whitespace-only strings to `""`.
2. **Unicode & HTML Normalization**: Applies Unicode `NFKC` normalization, unescapes HTML entities, and removes HTML tags and URLs.
3. **Lowercasing**: Normalizes uppercase emphasis (e.g., `"FACULTY DON'T"` -> `"faculty don't"`).
4. **Negation-Preserving Contraction Expansion**: Expands contractions such as `don't` -> `do not` and `can't` -> `cannot` before punctuation removal so negation cues remain intact.
5. **Punctuation & Whitespace Cleanup**: Replaces non-alphabetic characters with spaces and collapses repeated whitespace.
6. **Optional Stopword Removal (Validated via CV)**: Stopword filtering (preserving negation words `no`, `not`, `nor`, `never`, `neither`, `cannot`, `without`, etc.) was tested inside the 5-fold cross-validation grid. Both models achieved better CV Macro F1 with `remove_stopwords=False`, so full short-text context is preserved.

---

## TF-IDF Feature Extraction

TF-IDF (`TfidfVectorizer`) converts cleaned feedback strings into sparse weighted term vectors by balancing term frequency within a comment against inverse document frequency across the training corpus. Inside `src/train.py`, the vectorizer is fitted **strictly on training folds** inside the Scikit-learn `Pipeline` to prevent data leakage.

Tuned vectorizer settings selected for the winning Logistic Regression pipeline:
- `ngram_range=(1, 1)` (unigrams)
- `min_df=1`
- `max_df=0.95`
- `max_features=3000` (resulting vocabulary size: **1,273** terms)
- `sublinear_tf=False`

---

## Model Comparison & Controlled Optimization

Following a strict single-cycle optimization policy (`random_state=42`, 5-fold `StratifiedKFold` on the 848-row training set optimizing `f1_macro`):

| Model | Stage | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Neutral Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Multinomial Naive Bayes (Baseline) | Phase 1 - Train CV | 0.6958 | 0.4649 | 0.5004 | 0.4782 | 0.6576 | — |
| Logistic Regression (Baseline) | Phase 1 - Train CV | 0.7217 | 0.7179 | 0.5401 | 0.5403 | 0.6916 | — |
| Multinomial Naive Bayes (Tuned) | Phase 2 - Train CV | 0.6946 | 0.6834 | 0.5526 | 0.5683 | 0.6787 | — |
| **Logistic Regression (Tuned)** | **Phase 2 - Train CV** | **0.7146** | **0.6227** | **0.6214** | **0.6201** | **0.7144** | — |
| Multinomial Naive Bayes (Tuned) | Phase 4 - Test Set | 0.6573 | 0.5166 | 0.5018 | 0.5024 | 0.6418 | 0.1000 |
| **Logistic Regression (Tuned)** | **Phase 4 - Test Set** | **0.6479** | **0.5489** | **0.5503** | **0.5472** | **0.6517** | **0.3000** |

### Selected Model & Justification

- **Selected Model**: `Logistic Regression (Tuned)` (`C=5.0`, `class_weight="balanced"`, `remove_stopwords=False`, `ngram_range=(1, 1)`, `min_df=1`, `sublinear_tf=False`).
- **Runner-Up**: `Multinomial Naive Bayes (Tuned)` (`alpha=0.1`, `remove_stopwords=False`, `ngram_range=(1, 2)`, `min_df=2`, `sublinear_tf=True`).
- **Justification**: Logistic Regression achieved a higher 5-fold training CV Macro F1-score (**0.6201** vs. **0.5683**) and carried that advantage to the untouched test set (**0.5472** Macro F1 vs. **0.5024**, **0.6517** Weighted F1 vs. **0.6418**, and **3× higher minority-class Neutral recall** at **0.3000** vs. **0.1000**). While Naive Bayes had slightly higher raw test accuracy (`0.6573` vs. `0.6479`), it largely collapsed on the minority Neutral class (2/20 recalled).

---

## Actual Evaluation Metrics (Untouched Test Set, n = 213)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Positive** | 0.6983 | 0.7364 | 0.7168 | 110 |
| **Neutral** | 0.2400 | 0.3000 | 0.2667 | 20 |
| **Negative** | 0.7083 | 0.6145 | 0.6581 | 83 |
| **Macro Avg** | **0.5489** | **0.5503** | **0.5472** | **213** |
| **Weighted Avg** | **0.6592** | **0.6479** | **0.6517** | **213** |
| **Overall Accuracy** | — | — | **0.6479** | **213** |

![Confusion Matrix — Logistic Regression (Tuned)](reports/confusion_matrix.png)

---

## Application Interface & Visualizations

The Streamlit dashboard (`app.py`) provides five interactive views backed by the persisted Joblib pipeline and saved reports:

1. **Dashboard**: KPI metrics, interactive Plotly bar and donut charts, and active model summary.
2. **Individual Feedback Analysis**: Real-time feedback classification with model-estimated probability bars (explicitly noted as probability estimates, not certainty guarantees).
3. **Bulk CSV Analysis**: Safe multi-encoding CSV upload, column selector, empty-row preservation (`Skipped (Empty)`), sentiment filter, distribution charts, and annotated CSV download.
4. **Model Performance**: Live metrics loaded from `reports/evaluation_summary.json`, `reports/model_comparison.csv`, `reports/classification_report.csv`, interactive confusion matrix heatmap, and misclassified sample inspection (`reports/test_predictions.csv`).
5. **About Project**: Methodology, technology stack, dataset limitations, and future scope.

---

## Installation Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/aryan-gaikwad30/student-feedback-sentiment-analyzer.git
   cd student-feedback-sentiment-analyzer
   ```

2. **Create and activate a Python virtual environment**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. *(Optional)* Download NLTK English stopwords corpus (the preprocessing module also includes a built-in negation-safe fallback list for offline runs):
   ```bash
   python -c "import nltk; nltk.download('stopwords')"
   ```

---

## Execution Instructions

### Launch the Streamlit Application
```bash
streamlit run app.py
```

### Reproduce Dataset Validation, Model Training, and Evaluation
```bash
# 1. Acquire and validate the raw dataset -> generates data/processed/ & data_validation_report.json
python -m src.utils

# 2. Train baseline & tuned models, evaluate once on untouched test split, save model & reports
python -m src.train
```

### Run the Automated Test Suite
```bash
python -m pytest -v
```

---

## Project Structure

```text
student-feedback-sentiment-analyzer/
│
├── app.py                              # Streamlit web application (5 sections)
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore                          # Git ignore rules
├── .streamlit/
│   └── config.toml                     # Streamlit UI theme configuration
│
├── src/
│   ├── __init__.py
│   ├── utils.py                        # Safe CSV reading, dataset download & validation
│   ├── preprocessing.py                # Reusable negation-preserving NLP preprocessor
│   ├── evaluation.py                   # Metrics computation & Matplotlib report plots
│   ├── train.py                        # Leakage-free training, controlled CV, model selection
│   └── predict.py                      # Single & batch CSV prediction pipeline
│
├── models/
│   └── final_model.joblib              # Persisted tuned Logistic Regression pipeline
│
├── data/
│   ├── raw/
│   │   ├── DATASET_INFO.md             # Dataset provenance & license notes
│   │   └── student_feedback_raw.csv    # Original downloaded HEI dataset (1,086 rows)
│   └── processed/
│       └── student_feedback_clean.csv  # Validated deduplicated dataset (1,061 rows)
│
├── reports/
│   ├── data_validation_report.json     # Data quality & duplicate check metrics
│   ├── evaluation_summary.json         # Full CV & test evaluation summary
│   ├── model_comparison.csv            # NB vs LR baseline/tuned/test comparison
│   ├── classification_report.csv       # Per-class test-set metrics
│   ├── test_predictions.csv            # Untouched test-set actual vs predicted records
│   ├── class_distribution.png          # Dataset class distribution chart
│   └── confusion_matrix.png            # Test-set confusion matrix heatmap
│
├── tests/
│   ├── test_preprocessing.py           # NLP preprocessing unit tests (5 tests)
│   ├── test_prediction.py              # Model loading & single prediction tests (5 tests)
│   ├── test_csv_processing.py          # CSV encoding & batch processing tests (4 tests)
│   └── test_app_smoke.py               # Streamlit AppTest navigation smoke test (1 test)
│
└── assets/                             # Static assets directory
```

---

## Limitations

1. **Class Imbalance & Small Neutral Sample**: Only 99 Neutral records (9.33% of cleaned data; 20 in the test set) exist in the source dataset, limiting Neutral F1 (`0.2667`) and Neutral recall (`0.3000`).
2. **Short & Noisy Text**: Student comments average 7.57 words (median 7 words) and contain spelling typos (e.g., `teahcer`, `diffcult`, `sldies`) and colloquial phrasing, which sparse bag-of-words TF-IDF features cannot normalize semantically.
3. **Annotation Boundary Ambiguity**: Constructive suggestions (e.g., *"teacher should avoid favouritism"*) appear across both Negative and Neutral labels in the source dataset.
4. **Out-of-Vocabulary Terms**: Unseen domain terms outside the 1,273-term training vocabulary are ignored during TF-IDF transformation.

---

## Future Scope

- Expand the Neutral class with additional manually verified institutional student feedback surveys.
- Add aspect-level categorization (Teaching Methodology, Course Content, Assessment, Laboratory Facilities).
- Incorporate domain-specific spelling normalization and multi-semester trend comparison dashboards.
