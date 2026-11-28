"""Unit tests for single and batch prediction functionality."""

import joblib
import pytest

from src.predict import DEFAULT_MODEL_PATH, load_trained_model, predict_single
from src.utils import SENTIMENT_ORDER


@pytest.fixture(scope="module")
def trained_model():
    return load_trained_model(DEFAULT_MODEL_PATH)


def test_model_loads_correctly(trained_model):
    assert hasattr(trained_model, "predict")
    assert hasattr(trained_model, "predict_proba")
    assert set(trained_model.classes_) == set(SENTIMENT_ORDER)


def test_predict_single_valid_inputs_and_all_three_classes(trained_model):
    samples = [
        "The professor explains concepts clearly and is very supportive and helpful.",
        "Teacher has no knowledge of the subject and wastes class time.",
        "Teacher should give more practical examples and take attendance uniformly.",
    ]
    predicted_classes = set()
    for text in samples:
        res = predict_single(text, trained_model)
        assert res.is_valid is True
        assert res.predicted_sentiment in SENTIMENT_ORDER
        assert res.confidence is not None
        assert 0.0 <= res.confidence <= 1.0
        assert pytest.approx(sum(res.probabilities.values()), abs=0.02) == 1.0
        predicted_classes.add(res.predicted_sentiment)

    # Ensure model predicts all 3 sentiment categories across representative feedback
    assert predicted_classes == set(SENTIMENT_ORDER)


def test_predict_single_rejects_empty_and_missing(trained_model):
    for bad in ("", "   \n\t ", None):
        res = predict_single(bad, trained_model)
        assert res.is_valid is False
        assert res.predicted_sentiment == ""
        assert res.confidence is None
        assert res.message is not None


def test_load_trained_model_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_trained_model(tmp_path / "nonexistent.joblib")


def test_load_trained_model_invalid_artifact(tmp_path):
    bad_path = tmp_path / "bad_model.joblib"
    joblib.dump({"not_a_model": True}, bad_path)
    with pytest.raises(ValueError):
        load_trained_model(bad_path)
