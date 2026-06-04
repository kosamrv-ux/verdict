from src.pipeline import build_pipeline
from src.train import train


def test_pipeline_fits_and_predicts_tiny_corpus():
    # Words are repeated across same-class docs so they survive the pipeline's
    # min_df=2, and the assertions use vocabulary the model has actually seen.
    texts = [
        "great product works great",
        "works great and is great",
        "terrible product broke fast",
        "broke fast and terrible",
    ]
    labels = ["positive", "positive", "negative", "negative"]
    model = build_pipeline()
    model.fit(texts, labels)

    assert model.predict(["great works"])[0] == "positive"
    assert model.predict(["terrible broke"])[0] == "negative"


def test_training_meets_quality_bar(dataset_path):
    _, metrics, _ = train(dataset_path)
    # Synthetic data has clear signal; the model should comfortably clear this.
    assert metrics["accuracy"] >= 0.9
    assert metrics["f1_macro"] >= 0.9
