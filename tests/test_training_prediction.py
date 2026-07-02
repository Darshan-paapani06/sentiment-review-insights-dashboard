from pathlib import Path

from src.model_training import train_sentiment_model
from src.predict import predict_sentiment


def test_train_sample_model_and_predict(tmp_path):
    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"
    model, metrics = train_sentiment_model(sample=True, model_output_path=model_path, metrics_output_path=metrics_path)
    assert model_path.exists()
    assert metrics_path.exists()
    assert metrics["accuracy"] >= 0
    result = predict_sentiment("This is excellent and useful", model=model)
    assert result["sentiment"] in {"positive", "negative"}
    assert 0 <= result["confidence"] <= 1
