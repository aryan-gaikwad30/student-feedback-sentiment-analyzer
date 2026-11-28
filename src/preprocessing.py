"""Reusable NLP text preprocessing pipeline for training and inference."""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Negation and sentiment-critical words that must never be removed by stopword filtering
NEGATION_WORDS = frozenset(
    {
        "no",
        "not",
        "nor",
        "never",
        "neither",
        "none",
        "nothing",
        "nowhere",
        "cannot",
        "without",
        "hardly",
        "barely",
        "scarcely",
        "against",
    }
)

# Deterministic fallback English stopwords (excludes negation words)
_FALLBACK_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "my",
        "myself",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)

_CONTRACTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bcan['’]t\b"), "cannot"),
    (re.compile(r"\bwon['’]t\b"), "will not"),
    (re.compile(r"\bshan['’]t\b"), "shall not"),
    (re.compile(r"\bain['’]t\b"), "is not"),
    (re.compile(r"([a-z]+?)n['’]t\b"), r"\1 not"),
    (re.compile(r"\b([a-z]+)['’]re\b"), r"\1 are"),
    (re.compile(r"\b([a-z]+)['’]ve\b"), r"\1 have"),
    (re.compile(r"\b([a-z]+)['’]ll\b"), r"\1 will"),
    (re.compile(r"\b([a-z]+)['’]m\b"), r"\1 am"),
]

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def get_stopwords(preserve_negations: bool = True) -> frozenset[str]:
    """Return English stopwords using NLTK when available, falling back safely offline."""
    words: set[str]
    try:
        from nltk.corpus import stopwords

        words = set(stopwords.words("english"))
    except Exception:
        words = set(_FALLBACK_STOPWORDS)

    if preserve_negations:
        words -= NEGATION_WORDS
    return frozenset(words)


def clean_text(
    text: object,
    remove_stopwords: bool = False,
    stopwords_set: frozenset[str] | None = None,
) -> str:
    """Clean and normalize a single student feedback string.

    Steps:
    1. Handle None/NaN and non-string inputs safely.
    2. Normalize Unicode characters (e.g., non-breaking spaces) and unescape HTML entities.
    3. Lowercase normalization.
    4. Remove HTML tags and URLs.
    5. Expand common negation contractions (e.g., don't -> do not).
    6. Replace punctuation/digits/symbols with spaces and collapse whitespace.
    7. Optionally remove non-negation stopwords.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    if pd.isna(text):
        return ""

    raw = str(text)
    if not raw.strip():
        return ""

    normalized = unicodedata.normalize("NFKC", raw)
    normalized = html.unescape(normalized)
    normalized = normalized.lower()
    normalized = _HTML_TAG_RE.sub(" ", normalized)
    normalized = _URL_RE.sub(" ", normalized)

    for pattern, replacement in _CONTRACTIONS:
        normalized = pattern.sub(replacement, normalized)

    normalized = _NON_ALPHA_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()

    if not normalized:
        return ""

    if remove_stopwords:
        sw = stopwords_set if stopwords_set is not None else get_stopwords(preserve_negations=True)
        tokens = [tok for tok in normalized.split() if tok not in sw]
        return " ".join(tokens)

    return normalized


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible text preprocessing transformer."""

    def __init__(self, remove_stopwords: bool = False) -> None:
        self.remove_stopwords = remove_stopwords

    def fit(self, X: Iterable[object], y: object = None) -> "TextPreprocessor":
        """Stateless transformer; records effective stopword set."""
        self.stopwords_ = (
            get_stopwords(preserve_negations=True) if self.remove_stopwords else frozenset()
        )
        return self

    def transform(self, X: Iterable[object]) -> list[str]:
        """Clean a collection of feedback texts consistently."""
        sw = getattr(self, "stopwords_", None)
        if sw is None and self.remove_stopwords:
            sw = get_stopwords(preserve_negations=True)
        return [
            clean_text(item, remove_stopwords=self.remove_stopwords, stopwords_set=sw)
            for item in X
        ]
