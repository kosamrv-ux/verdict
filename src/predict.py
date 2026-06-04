"""Load the trained model and classify text. Doubles as a CLI demo.

Examples:
    python -m src.predict "this laptop is fantastic"
    echo "worst purchase ever" | python -m src.predict
"""

from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from pathlib import Path

import joblib

from .config import MODEL_PATH


@lru_cache(maxsize=1)
def _load_model(model_path: str):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"No model at {path}. Train it first: python -m src.train")
    return joblib.load(path)


def predict(texts: list[str], model_path: Path = MODEL_PATH) -> list[dict]:
    """Return [{text, label, confidence}] for each input string."""
    model = _load_model(str(model_path))
    labels = model.predict(texts)
    probs = model.predict_proba(texts)
    classes = list(model.classes_)

    results = []
    for text, label, row in zip(texts, labels, probs, strict=True):
        confidence = float(row[classes.index(label)])
        results.append({"text": text, "label": str(label), "confidence": round(confidence, 4)})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("texts", nargs="*", help="Text(s) to classify; reads stdin if omitted")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    texts = args.texts or [line.strip() for line in sys.stdin if line.strip()]
    if not texts:
        parser.error("provide text as arguments or via stdin")

    for r in predict(texts, args.model):
        print(f"[{r['label']:>8}  {r['confidence']:.0%}]  {r['text']}")


if __name__ == "__main__":
    main()
