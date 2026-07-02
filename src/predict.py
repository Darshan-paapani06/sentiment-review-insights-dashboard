"""Inference helpers for trained sentiment models."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import TRAINED_MODEL_PATH
from src.text_preprocessing import clean_text


def load_model(model_path: str | Path = TRAINED_MODEL_PATH) -> Pipeline:
    """Load a trained sentiment classification pipeline."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train it first with: python -m src.model_training --sample"
        )
    return joblib.load(model_path)


def _confidence_from_pipeline(model: Pipeline, cleaned_texts: list[str], predictions: np.ndarray) -> list[float]:
    """Return confidence values, supporting both probability and SVM decision scores."""
    classifier = model.named_steps.get("classifier")
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(cleaned_texts)
        class_to_index = {label: idx for idx, label in enumerate(model.classes_)}
        return [round(float(probabilities[i][class_to_index[pred]]), 4) for i, pred in enumerate(predictions)]
    if classifier is not None and hasattr(model, "decision_function"):
        raw_scores = model.decision_function(cleaned_texts)
        if np.ndim(raw_scores) == 1:
            confidence = 1 / (1 + np.exp(-np.abs(raw_scores)))
            return [round(float(score), 4) for score in confidence]
    return [0.5 for _ in predictions]


def predict_sentiment(text: str, model: Pipeline | None = None, model_path: str | Path = TRAINED_MODEL_PATH) -> dict:
    """Predict sentiment for a single review/tweet."""
    model = model or load_model(model_path)
    cleaned = clean_text(text)
    prediction = model.predict([cleaned])
    confidence = _confidence_from_pipeline(model, [cleaned], prediction)[0]
    return {
        "text": text,
        "clean_text": cleaned,
        "sentiment": str(prediction[0]),
        "confidence": confidence,
        "risk_level": confidence_to_risk(confidence, str(prediction[0])),
    }


def predict_dataframe(df: pd.DataFrame, text_column: str = "review", model: Pipeline | None = None) -> pd.DataFrame:
    """Predict sentiment for a DataFrame of reviews."""
    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' was not found in DataFrame")
    model = model or load_model()
    cleaned = df[text_column].fillna("").astype(str).apply(clean_text).tolist()
    predictions = model.predict(cleaned)
    confidence = _confidence_from_pipeline(model, cleaned, predictions)
    result = df.copy()
    result["predicted_sentiment"] = predictions
    result["confidence"] = confidence
    result["risk_level"] = [confidence_to_risk(c, s) for c, s in zip(confidence, predictions)]
    return result


def confidence_to_risk(confidence: float, sentiment: str) -> str:
    """Translate model output into a stakeholder-friendly review priority."""
    if sentiment == "negative" and confidence >= 0.85:
        return "Critical negative feedback"
    if sentiment == "negative" and confidence >= 0.65:
        return "High-priority negative feedback"
    if sentiment == "positive" and confidence >= 0.8:
        return "Strong positive feedback"
    return "Needs human review"
