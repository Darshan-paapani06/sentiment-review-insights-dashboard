"""Project-level configuration and filesystem paths."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
ASSETS_DIR = PROJECT_ROOT / "assets"

SAMPLE_DATA_PATH = DATA_DIR / "sample_reviews.csv"
TRAINED_MODEL_PATH = MODEL_DIR / "sentiment_model.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"
PREDICTION_REPORT_PATH = REPORTS_DIR / "prediction_report.csv"

STANFORD_IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"

TEXT_COLUMN_CANDIDATES = ["review", "text", "content", "comment", "tweet", "message"]
LABEL_COLUMN_CANDIDATES = ["sentiment", "label", "target", "class"]
RATING_COLUMN_CANDIDATES = ["rating", "stars", "score"]
DATE_COLUMN_CANDIDATES = ["date", "created_at", "timestamp", "review_date"]
PRODUCT_COLUMN_CANDIDATES = ["product", "product_name", "item", "category", "brand"]

RANDOM_STATE = 42
DEFAULT_TEST_SIZE = 0.2
DEFAULT_MODEL_TYPE = "logistic_regression"
DEFAULT_NGRAM_RANGE = (1, 2)

SENTIMENT_LABELS = ["negative", "positive"]


def ensure_directories() -> None:
    """Create project output directories if they do not exist."""
    for path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODEL_DIR, REPORTS_DIR]:
        path.mkdir(parents=True, exist_ok=True)
