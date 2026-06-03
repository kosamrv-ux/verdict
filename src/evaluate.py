"""Evaluate a saved model on a holdout split.

Usage:
    python -m src.evaluate --data data/reviews.csv --model models/model.joblib
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from .config import DATA_PATH, MODEL_PATH, RANDOM_STATE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    model = joblib.load(args.model)
    df = pd.read_csv(args.data)
    _, X_test, _, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=RANDOM_STATE
    )

    preds = model.predict(X_test)
    print(classification_report(y_test, preds))
    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_test, preds, labels=sorted(df["label"].unique())))


if __name__ == "__main__":
    main()
