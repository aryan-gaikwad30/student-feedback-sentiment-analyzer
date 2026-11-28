"""Unit tests for CSV reading, encoding fallback, and bulk batch processing."""

import io

import pandas as pd
import pytest

from src.predict import DEFAULT_MODEL_PATH, load_trained_model, predict_csv, predict_dataframe
from src.utils import SENTIMENT_ORDER, read_csv_safe


@pytest.fixture(scope="module")
def trained_model():
    return load_trained_model(DEFAULT_MODEL_PATH)


def test_read_csv_safe_handles_utf8_and_cp1252():
    utf8_bytes = "feedback,course\nGreat lecture!,CS101\n".encode("utf-8")
    df_utf8, enc1 = read_csv_safe(utf8_bytes)
    assert enc1 == "utf-8"
    assert len(df_utf8) == 1

    cp1252_bytes = "feedback,course\nTeacher\xa0was helpful,CS102\n".encode("cp1252")
    df_cp, enc2 = read_csv_safe(cp1252_bytes)
    assert enc2 in ("cp1252", "latin1")
    assert len(df_cp) == 1


def test_read_csv_safe_rejects_empty_and_malformed():
    with pytest.raises(ValueError):
        read_csv_safe(b"   \n ")

    with pytest.raises(ValueError):
        read_csv_safe(io.BytesIO(b""))


def test_predict_csv_preserves_columns_and_handles_empty_rows(trained_model):
    csv_payload = (
        "student_id,feedback_text\n"
        "1,Excellent teaching and clear notes\n"
        "2,   \n"
        "3,Worst lab facilities and poor explanations\n"
    ).encode("utf-8")

    result_df, summary, enc = predict_csv(
        io.BytesIO(csv_payload), text_column="feedback_text", model=trained_model
    )

    assert enc == "utf-8"
    assert "student_id" in result_df.columns
    assert "feedback_text" in result_df.columns
    assert "predicted_sentiment" in result_df.columns
    assert "model_confidence" in result_df.columns

    assert summary["total_rows"] == 3
    assert summary["analyzed_rows"] == 2
    assert summary["skipped_empty_rows"] == 1
    assert result_df.loc[1, "predicted_sentiment"] == "Skipped (Empty)"
    assert result_df.loc[0, "predicted_sentiment"] in SENTIMENT_ORDER
    assert result_df.loc[2, "predicted_sentiment"] in SENTIMENT_ORDER


def test_predict_dataframe_invalid_column_and_all_empty(trained_model):
    df = pd.DataFrame({"comments": ["Good class", "Bad lab"]})
    with pytest.raises(ValueError, match="not found"):
        predict_dataframe(df, text_column="missing_col", model=trained_model)

    df_empty = pd.DataFrame({"comments": ["", "   ", None]})
    with pytest.raises(ValueError, match="empty or missing"):
        predict_dataframe(df_empty, text_column="comments", model=trained_model)
