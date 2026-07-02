import pandas as pd

from src.data_loader import normalize_review_dataframe


def test_normalize_review_dataframe_infers_columns():
    df = pd.DataFrame({"text": ["Great product", "Bad support"], "label": ["positive", "negative"], "stars": [5, 1]})
    normalized = normalize_review_dataframe(df)
    assert list(normalized["sentiment"]) == ["positive", "negative"]
    assert "clean_review" in normalized.columns


def test_normalize_rating_to_sentiment_when_label_missing():
    df = pd.DataFrame({"review": ["Loved it", "Hated it", "Okay"], "rating": [5, 1, 3]})
    normalized = normalize_review_dataframe(df)
    assert list(normalized["sentiment"]) == ["positive", "negative", "neutral"]
