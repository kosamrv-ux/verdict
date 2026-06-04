"""Fixtures. Generates data and trains a model on first use if absent."""

import sys
from pathlib import Path

import joblib
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import csv  # noqa: E402

from data.make_reviews import generate  # noqa: E402
from src.config import DATA_PATH, MODEL_PATH  # noqa: E402
from src.train import train  # noqa: E402


@pytest.fixture(scope="session")
def dataset_path() -> Path:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        with DATA_PATH.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["text", "label"])
            writer.writerows(generate(2000))
    return DATA_PATH


@pytest.fixture(scope="session")
def trained_model(dataset_path):
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    model, _, _ = train(dataset_path)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model
