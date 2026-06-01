"""Generate a synthetic product-review sentiment dataset.

Reviews are assembled from sentiment-bearing templates and vocabulary with a
fixed seed, plus a sprinkle of label noise so the task isn't trivially
separable. This keeps the project self-contained and reproducible.

Usage:
    python data/make_reviews.py --rows 3000 --out data/reviews.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from random import Random

PRODUCTS = [
    "phone", "laptop", "headphones", "blender", "backpack", "camera",
    "keyboard", "mattress", "coffee maker", "watch", "speaker", "monitor",
]

POSITIVE = {
    "adjectives": [
        "excellent", "fantastic", "amazing", "reliable", "superb", "great",
        "wonderful", "outstanding", "solid", "impressive", "delightful", "perfect",
    ],
    "clauses": [
        "exceeded my expectations",
        "works flawlessly every time",
        "is worth every penny",
        "arrived early and well packaged",
        "has incredible battery life",
        "feels premium and well built",
        "I would happily buy again",
        "the quality is top notch",
    ],
}

NEGATIVE = {
    "adjectives": [
        "terrible", "awful", "disappointing", "flimsy", "useless", "horrible",
        "cheap", "frustrating", "defective", "overpriced", "unreliable", "poor",
    ],
    "clauses": [
        "broke within a week",
        "stopped working after a few days",
        "is a complete waste of money",
        "arrived damaged and dirty",
        "drains the battery instantly",
        "feels cheap and rattles",
        "I want a refund",
        "the quality is shockingly bad",
    ],
}

TEMPLATES = [
    "This {product} is {adj}. It {clause}.",
    "Absolutely {adj} {product} — it {clause}.",
    "The {product} {clause}; {adj} overall.",
    "I bought this {product} last month and it is {adj}.",
    "{adj} {product}. Honestly, it {clause}.",
    "Not sure what to say, but this {product} {clause}.",
]


def _review(rng: Random, sentiment: str) -> str:
    bank = POSITIVE if sentiment == "positive" else NEGATIVE
    template = rng.choice(TEMPLATES)
    return template.format(
        product=rng.choice(PRODUCTS),
        adj=rng.choice(bank["adjectives"]),
        clause=rng.choice(bank["clauses"]),
    )


def generate(rows: int, seed: int = 7, noise: float = 0.03) -> list[tuple[str, str]]:
    rng = Random(seed)
    out: list[tuple[str, str]] = []
    for _ in range(rows):
        sentiment = rng.choice(["positive", "negative"])
        text = _review(rng, sentiment)
        # Occasionally flip the label to simulate annotation noise / sarcasm.
        label = sentiment if rng.random() > noise else (
            "negative" if sentiment == "positive" else "positive"
        )
        out.append((text, label))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("data/reviews.csv"))
    args = parser.parse_args()

    rows = generate(args.rows, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["text", "label"])
        writer.writerows(rows)
    pos = sum(1 for _, lbl in rows if lbl == "positive")
    print(f"Wrote {len(rows)} reviews to {args.out} ({pos / len(rows):.0%} positive)")


if __name__ == "__main__":
    main()
