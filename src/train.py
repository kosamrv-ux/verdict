"""Train the sentiment classifier and persist it with its metrics.

Usage:
    python -m src.train --data data/reviews.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from .config import DATA_PATH, METRICS_PATH, MODEL_PATH, RANDOM_STATE
from .pipeline import build_pipeline


def train(data_path: Path):
    df = pd.read_csv(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=RANDOM_STATE
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "f1_macro": round(float(f1_score(y_test, preds, average="macro")), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    report = classification_report(y_test, preds)
    return model, metrics, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--model-out", type=Path, default=MODEL_PATH)
    parser.add_argument("--metrics-out", type=Path, default=METRICS_PATH)
    args = parser.parse_args()

    model, metrics, report = train(args.data)

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_out)
    args.metrics_out.write_text(json.dumps(metrics, indent=2))

    print(report)
    print(f"Saved model -> {args.model_out}")
    print(f"Metrics: {json.dumps(metrics)}")


if __name__ == "__main__":
    main()
