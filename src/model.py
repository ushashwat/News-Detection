"""Model and text vectoriser definitions."""

from typing import Any
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

SEED = 42


def build_logistic_regression() -> LogisticRegression:
    """Create L2-regularised Logistic Regression with balanced class weighting."""
    return LogisticRegression(
        class_weight="balanced",
        solver="liblinear",
        max_iter=2000,
        random_state=SEED,
    )


def get_vectorisers() -> dict[str, Any]:
    """Return four text-preparation vectorisers tailored to news classification."""
    return {
        "bag_of_words": CountVectorizer(
            max_features=30000,
            min_df=2,
            stop_words="english",
            dtype=np.float32,
        ),
        "tfidf_words": TfidfVectorizer(
            max_features=30000,
            min_df=2,
            stop_words="english",
            dtype=np.float32,
        ),
        "tfidf_ngrams": TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=30000,
            min_df=2,
            sublinear_tf=True,
            stop_words="english",
            dtype=np.float32,
        ),
        "tfidf_word_and_char": FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=15000,
                        min_df=2,
                        sublinear_tf=True,
                        stop_words="english",
                        dtype=np.float32,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 3),
                        max_features=10000,
                        min_df=10,
                        sublinear_tf=True,
                        dtype=np.float32,
                    ),
                ),
            ]
        ),
    }


def build_pipeline(name: str) -> Pipeline:
    """Pair a named text vectoriser with L2-regularised Logistic Regression."""
    vectorisers = get_vectorisers()
    if name not in vectorisers:
        raise ValueError(f"Unknown vectoriser: {name}")
    return Pipeline(
        [
            ("vec", vectorisers[name]),
            ("clf", build_logistic_regression()),
        ]
    )
