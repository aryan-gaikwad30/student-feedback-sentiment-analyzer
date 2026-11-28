"""Shared utilities for I/O, CSV encoding handling, dataset acquisition, and validation."""

from __future__ import annotations

import io
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

DATASET_SOURCE_URL = (
    "https://raw.githubusercontent.com/mbalvi/student_feedback_data/main/Student_Feedback.csv"
)
DATASET_REPO_URL = "https://github.com/mbalvi/student_feedback_data"
DATASET_LICENSE = "GNU General Public License v3.0 (GPL-3.0)"

RAW_DATASET_PATH = DATA_RAW_DIR / "student_feedback_raw.csv"
CLEAN_DATASET_PATH = DATA_PROCESSED_DIR / "student_feedback_clean.csv"
DATA_VALIDATION_REPORT_PATH = REPORTS_DIR / "data_validation_report.json"

SENTIMENT_ORDER = ["Positive", "Neutral", "Negative"]

LABEL_MAPPING: dict[str, str] = {
    "1": "Positive",
    "1.0": "Positive",
    "positive": "Positive",
    "pos": "Positive",
    "0": "Negative",
    "0.0": "Negative",
    "negative": "Negative",
    "neg": "Negative",
    "2": "Neutral",
    "2.0": "Neutral",
    "neutral": "Neutral",
    "neu": "Neutral",
}


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    for directory in (
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        MODELS_DIR,
        REPORTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def read_csv_safe(
    source: str | Path | bytes | io.BytesIO,
    encodings: tuple[str, ...] = ("utf-8", "utf-8-sig", "cp1252", "latin1"),
) -> tuple[pd.DataFrame, str]:
    """Read a CSV file or byte payload with safe encoding fallback.

    Returns a tuple of (DataFrame, encoding_used).
    Raises ValueError with an actionable message if parsing fails.
    """
    if isinstance(source, (str, Path)):
        raw_bytes = Path(source).read_bytes()
    elif isinstance(source, bytes):
        raw_bytes = source
    elif isinstance(source, io.BytesIO):
        raw_bytes = source.getvalue()
    elif hasattr(source, "read"):
        pos = source.tell() if hasattr(source, "tell") else None
        raw_bytes = source.read()
        if isinstance(raw_bytes, str):
            raw_bytes = raw_bytes.encode("utf-8")
        if pos is not None and hasattr(source, "seek"):
            source.seek(pos)
    else:
        raise ValueError("Unsupported CSV input type.")

    if not raw_bytes or not raw_bytes.strip():
        raise ValueError("The uploaded CSV file is empty.")

    last_error: Exception | None = None
    for enc in encodings:
        try:
            text = raw_bytes.decode(enc)
            df = pd.read_csv(io.StringIO(text))
            if df.empty and len(df.columns) == 0:
                raise ValueError("The CSV file contains no columns or rows.")
            return df, enc
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The CSV file contains no parseable data.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"Malformed CSV structure: {exc}") from exc

    raise ValueError(
        f"Unable to decode CSV using supported encodings {encodings}: {last_error}"
    )


def normalize_sentiment_label(value: Any) -> str | None:
    """Map raw sentiment values (numeric or string) to Positive/Negative/Neutral."""
    if pd.isna(value):
        return None
    key = str(value).strip().lower()
    return LABEL_MAPPING.get(key)


def _normalize_for_dedup(text: str) -> str:
    """Normalize text for duplicate and leakage detection."""
    collapsed = re.sub(r"\s+", " ", text.strip().lower())
    return collapsed


def download_raw_dataset(
    url: str = DATASET_SOURCE_URL,
    destination: Path = RAW_DATASET_PATH,
    force: bool = False,
) -> Path:
    """Download the raw student feedback dataset if not already present."""
    ensure_directories()
    if destination.exists() and not force:
        return destination

    with urllib.request.urlopen(url, timeout=30) as response:
        payload = response.read()
    destination.write_bytes(payload)
    return destination


def validate_and_clean_dataset(
    raw_path: Path = RAW_DATASET_PATH,
    clean_path: Path = CLEAN_DATASET_PATH,
    report_path: Path = DATA_VALIDATION_REPORT_PATH,
    text_col: str = "comments",
    label_col: str = "sentiments",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate raw dataset quality, normalize labels, remove duplicates/conflicts, and save outputs."""
    ensure_directories()
    df_raw, encoding_used = read_csv_safe(raw_path)

    if text_col not in df_raw.columns or label_col not in df_raw.columns:
        raise ValueError(
            f"Expected columns '{text_col}' and '{label_col}', found {df_raw.columns.tolist()}."
        )

    raw_rows = int(len(df_raw))
    missing_text = int(df_raw[text_col].isna().sum())
    missing_label = int(df_raw[label_col].isna().sum())

    working = df_raw[[text_col, label_col]].copy()
    working = working.rename(columns={text_col: "feedback", label_col: "raw_label"})

    working["feedback"] = working["feedback"].fillna("").astype(str).str.strip()
    empty_feedback = int((working["feedback"] == "").sum())
    working = working[working["feedback"] != ""].copy()

    working["sentiment"] = working["raw_label"].apply(normalize_sentiment_label)
    invalid_labels = int(working["sentiment"].isna().sum())
    working = working[working["sentiment"].notna()].copy()

    raw_class_distribution = (
        working["sentiment"].value_counts().reindex(SENTIMENT_ORDER, fill_value=0).to_dict()
    )

    working["_norm_text"] = working["feedback"].apply(_normalize_for_dedup)
    exact_duplicates_count = int(working.duplicated(subset=["feedback", "sentiment"]).sum())

    # Detect normalized texts assigned conflicting sentiment labels
    label_nunique = working.groupby("_norm_text")["sentiment"].nunique()
    conflicting_norms = set(label_nunique[label_nunique > 1].index)
    conflicting_rows_removed = int(working["_norm_text"].isin(conflicting_norms).sum())
    conflicting_examples = (
        working[working["_norm_text"].isin(conflicting_norms)][["feedback", "sentiment"]]
        .to_dict(orient="records")
    )

    working = working[~working["_norm_text"].isin(conflicting_norms)].copy()

    before_dedup = len(working)
    working = working.drop_duplicates(subset=["_norm_text"], keep="first").copy()
    normalized_duplicates_removed = int(before_dedup - len(working))

    clean_df = working[["feedback", "sentiment"]].reset_index(drop=True)
    clean_df.to_csv(clean_path, index=False, encoding="utf-8")

    clean_dist = (
        clean_df["sentiment"].value_counts().reindex(SENTIMENT_ORDER, fill_value=0).to_dict()
    )
    total_clean = int(len(clean_df))
    min_class_count = min(clean_dist.values()) if clean_dist else 0
    max_class_count = max(clean_dist.values()) if clean_dist else 0
    imbalance_ratio = (
        round(max_class_count / min_class_count, 2) if min_class_count > 0 else None
    )

    word_counts = clean_df["feedback"].str.split().str.len()
    char_counts = clean_df["feedback"].str.len()

    report: dict[str, Any] = {
        "source_url": DATASET_SOURCE_URL,
        "repository_url": DATASET_REPO_URL,
        "license": DATASET_LICENSE,
        "encoding_detected": encoding_used,
        "raw_rows": raw_rows,
        "raw_columns": df_raw.columns.tolist(),
        "missing_text_rows": missing_text,
        "missing_label_rows": missing_label,
        "empty_feedback_rows": empty_feedback,
        "invalid_label_rows": invalid_labels,
        "exact_duplicates_in_raw": exact_duplicates_count,
        "conflicting_label_rows_removed": conflicting_rows_removed,
        "conflicting_examples": conflicting_examples,
        "normalized_duplicates_removed": normalized_duplicates_removed,
        "clean_rows": total_clean,
        "raw_class_distribution": {k: int(v) for k, v in raw_class_distribution.items()},
        "clean_class_distribution": {k: int(v) for k, v in clean_dist.items()},
        "clean_class_percentages": {
            k: round((int(v) / total_clean) * 100, 2) if total_clean else 0.0
            for k, v in clean_dist.items()
        },
        "imbalance_ratio_max_to_min": imbalance_ratio,
        "text_quality": {
            "min_words": int(word_counts.min()) if total_clean else 0,
            "median_words": float(word_counts.median()) if total_clean else 0.0,
            "max_words": int(word_counts.max()) if total_clean else 0,
            "mean_words": round(float(word_counts.mean()), 2) if total_clean else 0.0,
            "min_chars": int(char_counts.min()) if total_clean else 0,
            "max_chars": int(char_counts.max()) if total_clean else 0,
            "non_ascii_rows": int(clean_df["feedback"].apply(lambda s: not s.isascii()).sum()),
        },
        "data_leakage_mitigation": (
            "Removed exact, case-normalized, and whitespace-normalized duplicate texts "
            "as well as conflicting-label duplicates prior to stratified train/test splitting."
        ),
    }

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return clean_df, report


def save_json(data: dict[str, Any], path: Path) -> None:
    """Persist dictionary data to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    """Load JSON dictionary from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    download_raw_dataset()
    _, validation_report = validate_and_clean_dataset()
    print(json.dumps(validation_report, indent=2))
