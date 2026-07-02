"""Data loading and normalization helpers."""
from __future__ import annotations

import tarfile
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

from src.config import (
    DATE_COLUMN_CANDIDATES,
    LABEL_COLUMN_CANDIDATES,
    PRODUCT_COLUMN_CANDIDATES,
    RATING_COLUMN_CANDIDATES,
    SAMPLE_DATA_PATH,
    STANFORD_IMDB_URL,
    TEXT_COLUMN_CANDIDATES,
    ensure_directories,
)
from src.sample_data import write_sample_csv
from src.text_preprocessing import clean_text


def infer_column(columns: list[str], candidates: list[str]) -> str | None:
    """Infer a column name from common alternatives."""
    lower_map = {column.lower().strip(): column for column in columns}
    for candidate in candidates:
        if candidate in lower_map:
            return lower_map[candidate]
    for column in columns:
        lowered = column.lower().strip()
        if any(candidate in lowered for candidate in candidates):
            return column
    return None


def normalize_sentiment_label(value: object) -> str:
    """Normalize explicit sentiment labels such as pos/neg and 0/1."""
    if value is None:
        return "unknown"
    text = str(value).strip().lower()
    positive_values = {"1", "positive", "pos", "good", "happy", "true", "yes"}
    negative_values = {"0", "negative", "neg", "bad", "unhappy", "false", "no"}
    if text in positive_values:
        return "positive"
    if text in negative_values:
        return "negative"
    return text


def normalize_rating_label(value: object) -> str:
    """Convert star ratings into sentiment labels."""
    try:
        numeric = float(value)
        if numeric >= 4:
            return "positive"
        if numeric <= 2:
            return "negative"
        return "neutral"
    except (TypeError, ValueError):
        return "unknown"


def normalize_review_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize arbitrary review/tweet datasets into a consistent schema."""
    if df.empty:
        raise ValueError("The dataset is empty. Please provide at least one review row.")

    text_col = infer_column(list(df.columns), TEXT_COLUMN_CANDIDATES)
    label_col = infer_column(list(df.columns), LABEL_COLUMN_CANDIDATES)
    rating_col = infer_column(list(df.columns), RATING_COLUMN_CANDIDATES)
    date_col = infer_column(list(df.columns), DATE_COLUMN_CANDIDATES)
    product_col = infer_column(list(df.columns), PRODUCT_COLUMN_CANDIDATES)

    if text_col is None:
        raise ValueError(
            "Could not find a text column. Use one of: " + ", ".join(TEXT_COLUMN_CANDIDATES)
        )

    normalized = pd.DataFrame()
    normalized["review"] = df[text_col].fillna("").astype(str)
    normalized["clean_review"] = normalized["review"].apply(clean_text)

    if label_col:
        normalized["sentiment"] = df[label_col].apply(normalize_sentiment_label)
    elif rating_col:
        normalized["sentiment"] = df[rating_col].apply(normalize_rating_label)
    else:
        normalized["sentiment"] = "unknown"

    if rating_col:
        normalized["rating"] = pd.to_numeric(df[rating_col], errors="coerce")
    else:
        normalized["rating"] = pd.NA

    if date_col:
        normalized["date"] = pd.to_datetime(df[date_col], errors="coerce")
    else:
        normalized["date"] = pd.NaT

    normalized["product"] = df[product_col].fillna("Unknown").astype(str) if product_col else "Unknown"
    normalized["review_length"] = normalized["review"].str.len()
    normalized = normalized[normalized["clean_review"].str.len() > 0].reset_index(drop=True)
    return normalized


def load_reviews(path: str | Path | None = None, sample: bool = False) -> pd.DataFrame:
    """Load reviews from CSV/XLSX or the built-in sample dataset."""
    ensure_directories()
    if sample or path is None:
        if not SAMPLE_DATA_PATH.exists():
            write_sample_csv(SAMPLE_DATA_PATH)
        path = SAMPLE_DATA_PATH

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    return normalize_review_dataframe(df)


def download_stanford_imdb(output_dir: str | Path) -> Path:
    """Download and extract the Stanford Large Movie Review Dataset.

    This helper is intentionally optional because the full dataset is large.
    It returns the extraction directory containing ``aclImdb``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / "aclImdb_v1.tar.gz"
    if not archive_path.exists():
        urllib.request.urlretrieve(STANFORD_IMDB_URL, archive_path)
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(output_dir)
    return output_dir / "aclImdb"


def imdb_directory_to_dataframe(imdb_dir: str | Path, split: str = "train") -> pd.DataFrame:
    """Convert the Stanford IMDB directory layout into a DataFrame."""
    imdb_dir = Path(imdb_dir)
    rows: list[dict[str, str]] = []
    for sentiment in ["pos", "neg"]:
        folder = imdb_dir / split / sentiment
        if not folder.exists():
            continue
        label = "positive" if sentiment == "pos" else "negative"
        for file_path in folder.glob("*.txt"):
            rows.append({"review": file_path.read_text(encoding="utf-8", errors="ignore"), "sentiment": label})
    return normalize_review_dataframe(pd.DataFrame(rows))
