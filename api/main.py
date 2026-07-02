"""FastAPI inference service for sentiment classification."""
from __future__ import annotations

from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException

from src.model_training import train_sentiment_model
from src.predict import predict_sentiment
from src.config import TRAINED_MODEL_PATH

app = FastAPI(
    title="Sentiment Review Insights API",
    description="Real-time sentiment classification API for product reviews and social media text.",
    version="1.0.0",
)


class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=2, description="Review, tweet, or feedback text")


class SentimentResponse(BaseModel):
    sentiment: str
    confidence: float
    risk_level: str
    clean_text: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_available": TRAINED_MODEL_PATH.exists()}


@app.post("/predict", response_model=SentimentResponse)
def predict(request: SentimentRequest) -> dict:
    if not TRAINED_MODEL_PATH.exists():
        train_sentiment_model(sample=True)
    try:
        return predict_sentiment(request.text)
    except Exception as exc:  # pragma: no cover - API safety net
        raise HTTPException(status_code=500, detail=str(exc)) from exc
