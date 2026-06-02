"""The TF-IDF + Logistic Regression text-classification pipeline."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import RANDOM_STATE
from .text import clean_text


def build_pipeline() -> Pipeline:
    """TF-IDF (word uni/bigrams) feeding a logistic-regression classifier.

    `clean_text` is passed as the vectorizer's preprocessor so the exact same
    normalisation is applied at train and inference time.
    """
    vectorizer = TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    classifier = LogisticRegression(
        max_iter=1000,
        C=4.0,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    return Pipeline(steps=[("tfidf", vectorizer), ("clf", classifier)])
