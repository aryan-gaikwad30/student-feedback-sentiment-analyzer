"""Unit tests for the NLP preprocessing pipeline."""

import numpy as np
import pandas as pd

from src.preprocessing import NEGATION_WORDS, TextPreprocessor, clean_text, get_stopwords


def test_clean_text_handles_missing_and_empty():
    assert clean_text(None) == ""
    assert clean_text(np.nan) == ""
    assert clean_text(pd.NA) == ""
    assert clean_text("   \t\n  ") == ""


def test_clean_text_removes_html_urls_and_normalizes_whitespace():
    raw = "<p>Great course!! Visit https://example.com/syllabus or www.uni.edu   now.</p>"
    cleaned = clean_text(raw)
    assert "<p>" not in cleaned
    assert "http" not in cleaned
    assert "www" not in cleaned
    assert cleaned == "great course visit or now"


def test_clean_text_preserves_negations_and_expands_contractions():
    raw = "FACULTY DON'T explain well and never give feedback!"
    cleaned_keep = clean_text(raw, remove_stopwords=False)
    cleaned_sw = clean_text(raw, remove_stopwords=True)

    assert "do not" in cleaned_keep
    assert "never" in cleaned_keep
    assert "not" in cleaned_sw
    assert "never" in cleaned_sw


def test_stopwords_preserve_negation_words():
    sw = get_stopwords(preserve_negations=True)
    for word in ("not", "no", "nor", "never", "neither", "cannot"):
        assert word in NEGATION_WORDS
        assert word not in sw


def test_text_preprocessor_sklearn_compatibility():
    inputs = pd.Series(
        [
            "Teacher was kind and helpful!",
            "<b>Poor</b> explanations at http://test.com",
            None,
        ]
    )
    transformer = TextPreprocessor(remove_stopwords=False)
    output = transformer.fit_transform(inputs)
    assert output == [
        "teacher was kind and helpful",
        "poor explanations at",
        "",
    ]
