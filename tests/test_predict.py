from src import predict as predict_module
from src.config import MODEL_PATH


def test_predict_returns_label_and_confidence(trained_model):
    predict_module._load_model.cache_clear()
    results = predict_module.predict(
        ["this phone is amazing and reliable", "terrible product, broke instantly"],
        model_path=MODEL_PATH,
    )
    assert len(results) == 2
    assert results[0]["label"] == "positive"
    assert results[1]["label"] == "negative"
    for r in results:
        assert 0.0 <= r["confidence"] <= 1.0
        assert "text" in r


def test_confidence_is_probability_of_predicted_class(trained_model):
    predict_module._load_model.cache_clear()
    [result] = predict_module.predict(["fantastic, exceeded expectations"], model_path=MODEL_PATH)
    assert result["confidence"] >= 0.5
