# verdict

A compact **NLP sentiment classifier** for product reviews. It pairs a TF-IDF
text representation with logistic regression in a single scikit-learn pipeline,
trains reproducibly, and ships a CLI demo for classifying arbitrary text.

```text
$ python -m src.predict "this laptop is fantastic and reliable" "worst purchase ever, broke in a day"
[positive  96%]  this laptop is fantastic and reliable
[negative  87%]  worst purchase ever, broke in a day
```

## How it works

```
data/make_reviews.py  →  data/reviews.csv     (reproducible synthetic reviews)
src/text.py           →  clean_text(): lowercase, strip URLs/numbers/punctuation
src/pipeline.py       →  TfidfVectorizer(1–2 grams) → LogisticRegression
src/train.py          →  fit, evaluate, save models/model.joblib + metrics.json
src/predict.py        →  load model, classify text (importable + CLI demo)
```

`clean_text` is wired in as the vectorizer's `preprocessor`, so the serialized
model applies identical normalisation at inference time — train/serve parity for
free. The classifier exposes calibrated probabilities, surfaced as a confidence
score in the demo.

On the bundled dataset the model reaches **~98% accuracy / 0.98 macro-F1** on a
held-out split (see [`models/metrics.json`](models/metrics.json)).

## The data

`data/make_reviews.py` builds a balanced positive/negative review set from
sentiment-bearing templates and vocabulary, with a fixed seed and a small amount
of label noise so the task is realistic rather than trivially separable. No
downloads, no licensing — everything is generated locally.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python data/make_reviews.py        # writes data/reviews.csv
python -m src.train                # trains + saves models/model.joblib
python -m src.evaluate             # classification report + confusion matrix
python -m src.predict "great value, highly recommend"
```

You can also pipe text in:

```bash
echo "this blender is loud and broke fast" | python -m src.predict
```

## Testing & linting

```bash
pytest          # text cleaning, pipeline behaviour, training quality gate, predict API
ruff check .
```

`tests/test_pipeline.py` enforces an accuracy/F1 **quality gate** so pipeline
regressions fail CI. The suite generates data and trains a model on first run if
the artifacts are missing. CI runs lint, a train/evaluate smoke step, and the
tests on Python 3.10 and 3.12.

## Extending

The pipeline is intentionally simple and fast. Natural next steps: swap the
classifier for a linear SVM, add character n-grams for typo robustness, or
fine-tune a small transformer (e.g. DistilBERT) behind the same `predict`
interface.

## License

MIT — see [LICENSE](LICENSE).
