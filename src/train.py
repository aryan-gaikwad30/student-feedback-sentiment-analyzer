"""Training, controlled hyperparameter tuning, model comparison, and persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.evaluation import (
    compute_classification_metrics,
    save_class_distribution_plot,
    save_classification_report_csv,
    save_confusion_matrix_plot,
)
from src.preprocessing import TextPreprocessor
from src.utils import (
    CLEAN_DATASET_PATH,
    DATA_VALIDATION_REPORT_PATH,
    MODELS_DIR,
    REPORTS_DIR,
    SENTIMENT_ORDER,
    download_raw_dataset,
    ensure_directories,
    load_json,
    save_json,
    validate_and_clean_dataset,
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

MODEL_PATH = MODELS_DIR / "final_model.joblib"
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.csv"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"
CLASS_DISTRIBUTION_PATH = REPORTS_DIR / "class_distribution.png"
EVALUATION_SUMMARY_PATH = REPORTS_DIR / "evaluation_summary.json"
TEST_PREDICTIONS_PATH = REPORTS_DIR / "test_predictions.csv"


def build_pipeline(classifier: Any, remove_stopwords: bool = False) -> Pipeline:
    """Create an end-to-end leakage-free Scikit-learn Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", TextPreprocessor(remove_stopwords=remove_stopwords)),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    max_features=3000,
                    sublinear_tf=True,
                ),
            ),
            ("clf", classifier),
        ]
    )


def _evaluate_baseline_cv(
    pipeline: Pipeline,
    X_train: pd.Series,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> dict[str, float]:
    """Run training-only cross-validation for a baseline pipeline."""
    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "precision_macro": "precision_macro",
            "recall_macro": "recall_macro",
            "f1_macro": "f1_macro",
            "f1_weighted": "f1_weighted",
        },
        n_jobs=-1,
    )
    return {
        "cv_accuracy": round(float(scores["test_accuracy"].mean()), 4),
        "cv_precision_macro": round(float(scores["test_precision_macro"].mean()), 4),
        "cv_recall_macro": round(float(scores["test_recall_macro"].mean()), 4),
        "cv_f1_macro": round(float(scores["test_f1_macro"].mean()), 4),
        "cv_f1_weighted": round(float(scores["test_f1_weighted"].mean()), 4),
    }


def _run_controlled_tuning(
    pipeline: Pipeline,
    param_grid: dict[str, list[Any]],
    X_train: pd.Series,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> tuple[Pipeline, dict[str, Any], float]:
    """Perform one controlled GridSearchCV cycle on training data only."""
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        refit=True,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_, round(float(search.best_score_), 4)


def run_training_pipeline(
    dataset_path: Path = CLEAN_DATASET_PATH,
    model_output_path: Path = MODEL_PATH,
) -> dict[str, Any]:
    """Execute Phases 1-5 of training, controlled tuning, evaluation, and saving."""
    ensure_directories()

    if not dataset_path.exists():
        download_raw_dataset()
        validate_and_clean_dataset()

    df = pd.read_csv(dataset_path, encoding="utf-8")
    X = df["feedback"].astype(str)
    y = df["sentiment"].astype(str)

    # Stratified train/test split (80/20) with fixed seed
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # Phase 1: Baseline models evaluated strictly via training CV
    nb_baseline = build_pipeline(MultinomialNB(alpha=1.0), remove_stopwords=False)
    lr_baseline = build_pipeline(
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        remove_stopwords=False,
    )

    nb_base_cv = _evaluate_baseline_cv(nb_baseline, X_train, y_train, cv)
    lr_base_cv = _evaluate_baseline_cv(lr_baseline, X_train, y_train, cv)

    # Phase 2: One controlled hyperparameter optimization cycle (training CV only)
    common_tfidf_grid: dict[str, list[Any]] = {
        "preprocessor__remove_stopwords": [False, True],
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [1, 2],
        "tfidf__sublinear_tf": [True, False],
    }

    nb_grid = {
        **common_tfidf_grid,
        "clf__alpha": [0.1, 0.5, 1.0, 2.0],
    }
    lr_grid = {
        **common_tfidf_grid,
        "clf__C": [0.25, 0.5, 1.0, 2.0, 5.0],
        "clf__class_weight": [None, "balanced"],
    }

    nb_tuned, nb_best_params, nb_cv_f1 = _run_controlled_tuning(
        build_pipeline(MultinomialNB()), nb_grid, X_train, y_train, cv
    )
    lr_tuned, lr_best_params, lr_cv_f1 = _run_controlled_tuning(
        build_pipeline(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        lr_grid,
        X_train,
        y_train,
        cv,
    )

    nb_tuned_cv = _evaluate_baseline_cv(nb_tuned, X_train, y_train, cv)
    lr_tuned_cv = _evaluate_baseline_cv(lr_tuned, X_train, y_train, cv)

    # Phase 3: Model selection strictly from training CV metrics (Macro F1 primary)
    if lr_cv_f1 >= nb_cv_f1:
        selected_key = "logistic_regression"
        selected_name = "Logistic Regression (Tuned)"
        selected_model = lr_tuned
        other_name = "Multinomial Naive Bayes (Tuned)"
        selection_reason = (
            f"Selected Logistic Regression based on higher 5-fold training CV Macro F1-score "
            f"({lr_cv_f1:.4f} vs {nb_cv_f1:.4f}), balancing overall accuracy and minority-class (Neutral) performance."
        )
    else:
        selected_key = "multinomial_nb"
        selected_name = "Multinomial Naive Bayes (Tuned)"
        selected_model = nb_tuned
        other_name = "Logistic Regression (Tuned)"
        selection_reason = (
            f"Selected Multinomial Naive Bayes based on higher 5-fold training CV Macro F1-score "
            f"({nb_cv_f1:.4f} vs {lr_cv_f1:.4f})."
        )

    # Phase 4: Single evaluation on untouched test set (no further tuning after this point)
    nb_test_pred = nb_tuned.predict(X_test)
    lr_test_pred = lr_tuned.predict(X_test)

    nb_test_metrics = compute_classification_metrics(y_test, nb_test_pred)
    lr_test_metrics = compute_classification_metrics(y_test, lr_test_pred)

    selected_test_pred = lr_test_pred if selected_key == "logistic_regression" else nb_test_pred
    selected_test_metrics = (
        lr_test_metrics if selected_key == "logistic_regression" else nb_test_metrics
    )

    comparison_rows = [
        {
            "model": "Multinomial Naive Bayes (Baseline)",
            "stage": "Phase 1 - Train CV",
            "accuracy": nb_base_cv["cv_accuracy"],
            "precision_macro": nb_base_cv["cv_precision_macro"],
            "recall_macro": nb_base_cv["cv_recall_macro"],
            "f1_macro": nb_base_cv["cv_f1_macro"],
            "f1_weighted": nb_base_cv["cv_f1_weighted"],
            "neutral_recall": None,
            "selected": False,
        },
        {
            "model": "Logistic Regression (Baseline)",
            "stage": "Phase 1 - Train CV",
            "accuracy": lr_base_cv["cv_accuracy"],
            "precision_macro": lr_base_cv["cv_precision_macro"],
            "recall_macro": lr_base_cv["cv_recall_macro"],
            "f1_macro": lr_base_cv["cv_f1_macro"],
            "f1_weighted": lr_base_cv["cv_f1_weighted"],
            "neutral_recall": None,
            "selected": False,
        },
        {
            "model": "Multinomial Naive Bayes (Tuned)",
            "stage": "Phase 2 - Train CV",
            "accuracy": nb_tuned_cv["cv_accuracy"],
            "precision_macro": nb_tuned_cv["cv_precision_macro"],
            "recall_macro": nb_tuned_cv["cv_recall_macro"],
            "f1_macro": nb_tuned_cv["cv_f1_macro"],
            "f1_weighted": nb_tuned_cv["cv_f1_weighted"],
            "neutral_recall": None,
            "selected": selected_key == "multinomial_nb",
        },
        {
            "model": "Logistic Regression (Tuned)",
            "stage": "Phase 2 - Train CV",
            "accuracy": lr_tuned_cv["cv_accuracy"],
            "precision_macro": lr_tuned_cv["cv_precision_macro"],
            "recall_macro": lr_tuned_cv["cv_recall_macro"],
            "f1_macro": lr_tuned_cv["cv_f1_macro"],
            "f1_weighted": lr_tuned_cv["cv_f1_weighted"],
            "neutral_recall": None,
            "selected": selected_key == "logistic_regression",
        },
        {
            "model": "Multinomial Naive Bayes (Tuned)",
            "stage": "Phase 4 - Test Set",
            "accuracy": nb_test_metrics["accuracy"],
            "precision_macro": nb_test_metrics["precision_macro"],
            "recall_macro": nb_test_metrics["recall_macro"],
            "f1_macro": nb_test_metrics["f1_macro"],
            "f1_weighted": nb_test_metrics["f1_weighted"],
            "neutral_recall": nb_test_metrics["per_class"]["Neutral"]["recall"],
            "selected": selected_key == "multinomial_nb",
        },
        {
            "model": "Logistic Regression (Tuned)",
            "stage": "Phase 4 - Test Set",
            "accuracy": lr_test_metrics["accuracy"],
            "precision_macro": lr_test_metrics["precision_macro"],
            "recall_macro": lr_test_metrics["recall_macro"],
            "f1_macro": lr_test_metrics["f1_macro"],
            "f1_weighted": lr_test_metrics["f1_weighted"],
            "neutral_recall": lr_test_metrics["per_class"]["Neutral"]["recall"],
            "selected": selected_key == "logistic_regression",
        },
    ]

    pd.DataFrame(comparison_rows).to_csv(
        MODEL_COMPARISON_PATH, index=False, encoding="utf-8"
    )
    save_classification_report_csv(
        y_test, selected_test_pred, output_path=CLASSIFICATION_REPORT_PATH
    )
    save_confusion_matrix_plot(
        selected_test_metrics["confusion_matrix"],
        model_name=selected_name,
        output_path=CONFUSION_MATRIX_PATH,
    )

    class_dist = (
        df["sentiment"].value_counts().reindex(SENTIMENT_ORDER, fill_value=0).to_dict()
    )
    save_class_distribution_plot(
        {k: int(v) for k, v in class_dist.items()},
        output_path=CLASS_DISTRIBUTION_PATH,
    )

    # Save test-set predictions for actual vs predicted error analysis
    probs = selected_model.predict_proba(X_test)
    classes = list(selected_model.classes_)
    test_pred_df = pd.DataFrame(
        {
            "feedback": X_test.values,
            "actual_sentiment": y_test.values,
            "predicted_sentiment": selected_test_pred,
            "is_correct": (y_test.values == selected_test_pred),
            "confidence": probs.max(axis=1).round(4),
        }
    )
    for idx, cls_name in enumerate(classes):
        test_pred_df[f"prob_{cls_name.lower()}"] = probs[:, idx].round(4)
    test_pred_df.to_csv(TEST_PREDICTIONS_PATH, index=False, encoding="utf-8")

    # Phase 5: Persist final trained pipeline
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, model_output_path)

    validation_info = (
        load_json(DATA_VALIDATION_REPORT_PATH)
        if DATA_VALIDATION_REPORT_PATH.exists()
        else {}
    )

    summary: dict[str, Any] = {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "split_counts": {
            "total_clean_samples": int(len(df)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "train_distribution": {
                k: int(v)
                for k, v in y_train.value_counts()
                .reindex(SENTIMENT_ORDER, fill_value=0)
                .items()
            },
            "test_distribution": {
                k: int(v)
                for k, v in y_test.value_counts()
                .reindex(SENTIMENT_ORDER, fill_value=0)
                .items()
            },
        },
        "dataset_summary": validation_info,
        "selected_model": selected_name,
        "runner_up_model": other_name,
        "selection_justification": selection_reason,
        "vocab_size": int(len(selected_model.named_steps["tfidf"].vocabulary_)),
        "models": {
            "multinomial_nb": {
                "baseline_cv": nb_base_cv,
                "tuned_cv": nb_tuned_cv,
                "best_params": {k: str(v) if isinstance(v, tuple) else v for k, v in nb_best_params.items()},
                "test_metrics": nb_test_metrics,
            },
            "logistic_regression": {
                "baseline_cv": lr_base_cv,
                "tuned_cv": lr_tuned_cv,
                "best_params": {k: str(v) if isinstance(v, tuple) else v for k, v in lr_best_params.items()},
                "test_metrics": lr_test_metrics,
            },
        },
        "selected_test_metrics": selected_test_metrics,
    }
    save_json(summary, EVALUATION_SUMMARY_PATH)
    return summary


if __name__ == "__main__":
    result = run_training_pipeline()
    print(f"Selected Model: {result['selected_model']}")
    print(f"Selection Reason: {result['selection_justification']}")
    print(f"Test Metrics: {result['selected_test_metrics']}")
