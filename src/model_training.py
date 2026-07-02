"""Model training pipeline for sentiment classification."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    DEFAULT_MODEL_TYPE,
    DEFAULT_NGRAM_RANGE,
    DEFAULT_TEST_SIZE,
    METRICS_PATH,
    RANDOM_STATE,
    TRAINED_MODEL_PATH,
    ensure_directories,
)
from src.data_loader import load_reviews

ModelType = Literal["logistic_regression", "naive_bayes", "linear_svm"]


def build_pipeline(model_type: ModelType = DEFAULT_MODEL_TYPE, max_features: int = 20000) -> Pipeline:
    """Build a TF-IDF + classifier pipeline."""
    if model_type == "logistic_regression":
        classifier = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    elif model_type == "naive_bayes":
        classifier = MultinomialNB(alpha=0.5)
    elif model_type == "linear_svm":
        classifier = LinearSVC(class_weight="balanced", random_state=RANDOM_STATE)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=False,
                    ngram_range=DEFAULT_NGRAM_RANGE,
                    min_df=1,
                    max_df=0.95,
                    max_features=max_features,
                    sublinear_tf=True,
                ),
            ),
            ("classifier", classifier),
        ]
    )


def evaluate_predictions(y_true: pd.Series, y_pred: list[str]) -> dict:
    """Return classification metrics in a JSON-serializable structure."""
    labels = sorted(set(y_true).union(set(y_pred)))
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(y_true, y_pred, labels=labels, zero_division=0, output_dict=True),
    }


def train_sentiment_model(
    dataset_path: str | Path | None = None,
    sample: bool = False,
    model_type: ModelType = DEFAULT_MODEL_TYPE,
    test_size: float = DEFAULT_TEST_SIZE,
    max_features: int = 20000,
    model_output_path: str | Path = TRAINED_MODEL_PATH,
    metrics_output_path: str | Path = METRICS_PATH,
) -> tuple[Pipeline, dict]:
    """Train a sentiment classifier and persist the model + metrics."""
    ensure_directories()
    df = load_reviews(dataset_path, sample=sample)
    df = df[df["sentiment"].isin(["positive", "negative"])].copy()
    if df["sentiment"].nunique() < 2:
        raise ValueError("Training requires at least two sentiment classes: positive and negative.")

    stratify = df["sentiment"] if min(df["sentiment"].value_counts()) >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        df["clean_review"],
        df["sentiment"],
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )

    pipeline = build_pipeline(model_type=model_type, max_features=max_features)
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    metrics = evaluate_predictions(y_test, list(predictions))
    metrics.update(
        {
            "model_type": model_type,
            "training_rows": int(len(x_train)),
            "testing_rows": int(len(x_test)),
            "max_features": int(max_features),
        }
    )

    model_output_path = Path(model_output_path)
    metrics_output_path = Path(metrics_output_path)
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_output_path)
    metrics_output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return pipeline, metrics


def train_multiple_models(dataset_path: str | Path | None = None, sample: bool = False) -> pd.DataFrame:
    """Train multiple classical baselines and return a leaderboard."""
    rows = []
    for model_type in ["logistic_regression", "naive_bayes", "linear_svm"]:
        _, metrics = train_sentiment_model(dataset_path, sample=sample, model_type=model_type)
        rows.append(
            {
                "model": model_type,
                "accuracy": metrics["accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
            }
        )
    return pd.DataFrame(rows).sort_values("f1_macro", ascending=False).reset_index(drop=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Train sentiment analysis model")
    parser.add_argument("--file", type=str, default=None, help="Path to review CSV/XLSX")
    parser.add_argument("--sample", action="store_true", help="Train on built-in sample data")
    parser.add_argument(
        "--model-type",
        choices=["logistic_regression", "naive_bayes", "linear_svm"],
        default="logistic_regression",
    )
    parser.add_argument("--max-features", type=int, default=20000)
    args = parser.parse_args()

    _, metrics = train_sentiment_model(
        dataset_path=args.file,
        sample=args.sample or args.file is None,
        model_type=args.model_type,
        max_features=args.max_features,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
