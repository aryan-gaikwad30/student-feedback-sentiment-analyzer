"""Inference and batch CSV sentiment prediction pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.utils import MODELS_DIR, SENTIMENT_ORDER, read_csv_safe

DEFAULT_MODEL_PATH = MODELS_DIR / "final_model.joblib"

PREDICTION_COLUMNS = [
    "predicted_sentiment",
    "model_confidence",
    "prob_positive",
    "prob_neutral",
    "prob_negative",
]


@dataclass(frozen=True)
class PredictionResult:
    """Structured result for a single student feedback prediction."""

    feedback: str
    predicted_sentiment: str
    confidence: float | None
    probabilities: dict[str, float]
    is_valid: bool
    message: str | None = None


def load_trained_model(model_path: Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load the persisted Scikit-learn sentiment pipeline via Joblib."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model artifact not found at '{model_path}'. "
            "Run `python -m src.train` to generate the model."
        )
    model = joblib.load(model_path)
    if not hasattr(model, "predict"):
        raise ValueError("Loaded artifact is not a valid Scikit-learn estimator/pipeline.")
    return model


def _extract_class_probabilities(
    model: Pipeline, texts: list[str]
) -> tuple[np.ndarray, list[dict[str, float]], list[float | None]]:
    """Run batch prediction and return labels, per-class probabilities, and max confidence."""
    preds = model.predict(texts)

    if hasattr(model, "predict_proba"):
        raw_probs = model.predict_proba(texts)
        classes = [str(c) for c in getattr(model, "classes_", SENTIMENT_ORDER)]
        prob_dicts: list[dict[str, float]] = []
        confidences: list[float | None] = []
        for row in raw_probs:
            mapping = {cls: round(float(val), 4) for cls, val in zip(classes, row)}
            ordered = {
                lbl: mapping.get(lbl, 0.0) for lbl in SENTIMENT_ORDER
            }
            prob_dicts.append(ordered)
            confidences.append(round(float(np.max(row)), 4))
        return preds, prob_dicts, confidences

    empty_probs = [{lbl: 0.0 for lbl in SENTIMENT_ORDER} for _ in texts]
    none_confs: list[float | None] = [None for _ in texts]
    return preds, empty_probs, none_confs


def predict_single(feedback: str, model: Pipeline) -> PredictionResult:
    """Predict sentiment and model-estimated probabilities for one feedback entry."""
    if feedback is None or not str(feedback).strip():
        return PredictionResult(
            feedback="" if feedback is None else str(feedback),
            predicted_sentiment="",
            confidence=None,
            probabilities={lbl: 0.0 for lbl in SENTIMENT_ORDER},
            is_valid=False,
            message="Please enter non-empty student feedback text.",
        )

    cleaned_input = str(feedback).strip()
    preds, prob_dicts, confidences = _extract_class_probabilities(model, [cleaned_input])
    return PredictionResult(
        feedback=cleaned_input,
        predicted_sentiment=str(preds[0]),
        confidence=confidences[0],
        probabilities=prob_dicts[0],
        is_valid=True,
        message=None,
    )


def predict_dataframe(
    df: pd.DataFrame,
    text_column: str,
    model: Pipeline,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and predict sentiment for all rows in a DataFrame efficiently in batch."""
    if df is None or df.empty:
        raise ValueError("The provided CSV contains no rows to analyze.")
    if text_column not in df.columns:
        raise ValueError(
            f"Column '{text_column}' was not found. Available columns: {df.columns.tolist()}"
        )

    result_df = df.copy()
    series = result_df[text_column].fillna("").astype(str).str.strip()
    valid_mask = series != ""
    valid_texts = series[valid_mask].tolist()

    if not valid_texts:
        raise ValueError(
            f"All entries in column '{text_column}' are empty or missing."
        )

    result_df["predicted_sentiment"] = "Skipped (Empty)"
    result_df["model_confidence"] = np.nan
    result_df["prob_positive"] = np.nan
    result_df["prob_neutral"] = np.nan
    result_df["prob_negative"] = np.nan

    preds, prob_dicts, confidences = _extract_class_probabilities(model, valid_texts)

    valid_indices = result_df.index[valid_mask]
    result_df.loc[valid_indices, "predicted_sentiment"] = [str(p) for p in preds]
    result_df.loc[valid_indices, "model_confidence"] = confidences
    result_df.loc[valid_indices, "prob_positive"] = [p["Positive"] for p in prob_dicts]
    result_df.loc[valid_indices, "prob_neutral"] = [p["Neutral"] for p in prob_dicts]
    result_df.loc[valid_indices, "prob_negative"] = [p["Negative"] for p in prob_dicts]

    counts = (
        result_df.loc[valid_indices, "predicted_sentiment"]
        .value_counts()
        .reindex(SENTIMENT_ORDER, fill_value=0)
        .to_dict()
    )
    total_valid = int(valid_mask.sum())
    skipped_empty = int((~valid_mask).sum())

    summary = {
        "total_rows": int(len(result_df)),
        "analyzed_rows": total_valid,
        "skipped_empty_rows": skipped_empty,
        "sentiment_counts": {k: int(v) for k, v in counts.items()},
        "sentiment_percentages": {
            k: round((int(v) / total_valid) * 100, 2) if total_valid else 0.0
            for k, v in counts.items()
        },
        "average_confidence": (
            round(float(result_df.loc[valid_indices, "model_confidence"].mean()), 4)
            if result_df.loc[valid_indices, "model_confidence"].notna().any()
            else None
        ),
    }
    return result_df, summary


def predict_csv(
    source: Any,
    text_column: str,
    model: Pipeline,
) -> tuple[pd.DataFrame, dict[str, Any], str]:
    """Read a CSV safely and run batch sentiment predictions."""
    df, encoding_used = read_csv_safe(source)
    result_df, summary = predict_dataframe(df, text_column=text_column, model=model)
    summary["encoding_used"] = encoding_used
    return result_df, summary, encoding_used
