"""Optional BERT utilities.

The main project intentionally uses a lightweight TF-IDF model so the repository runs on normal laptops.
This module documents and scaffolds how to add transformer-based inference/fine-tuning when GPU resources
or hosted notebooks are available.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TransformerSentimentResult:
    label: str
    score: float


class OptionalBertSentimentAnalyzer:
    """Load a Hugging Face sentiment model lazily.

    Transformers is imported only inside the constructor so the base project remains lightweight.
    """

    def __init__(self, model_name: str = "distilbert-base-uncased-finetuned-sst-2-english") -> None:
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise ImportError(
                "Install transformers and torch to use BERT mode: pip install transformers torch"
            ) from exc
        self.classifier = pipeline("sentiment-analysis", model=model_name)

    def predict(self, text: str) -> TransformerSentimentResult:
        result = self.classifier(text[:512])[0]
        label = "positive" if result["label"].upper().startswith("POS") else "negative"
        return TransformerSentimentResult(label=label, score=float(result["score"]))
