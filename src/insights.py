"""Insight generation for sentiment dashboards."""
from __future__ import annotations

from collections import Counter

import pandas as pd

from src.text_preprocessing import BASIC_STOPWORDS, clean_text

NEGATIVE_TERMS = {
    "bad", "broken", "crash", "crashing", "delay", "delayed", "disappointing", "expensive",
    "frustrating", "ignored", "issue", "late", "poor", "pending", "refund", "slow", "terrible",
    "wrong", "worst", "noisy", "disconnects", "cancelling", "canceling", "hot", "outdated",
}


def sentiment_distribution(df: pd.DataFrame, label_column: str = "sentiment") -> pd.DataFrame:
    """Return sentiment counts and percentages."""
    if label_column not in df.columns:
        return pd.DataFrame(columns=["sentiment", "count", "percentage"])
    counts = df[label_column].value_counts(dropna=False).rename_axis("sentiment").reset_index(name="count")
    total = counts["count"].sum() or 1
    counts["percentage"] = (counts["count"] / total * 100).round(2)
    return counts


def sentiment_trend(df: pd.DataFrame, date_column: str = "date", label_column: str = "sentiment") -> pd.DataFrame:
    """Aggregate positive/negative review counts by month."""
    if date_column not in df.columns or label_column not in df.columns:
        return pd.DataFrame(columns=["period", "sentiment", "count"])
    data = df.copy()
    data[date_column] = pd.to_datetime(data[date_column], errors="coerce")
    data = data.dropna(subset=[date_column])
    if data.empty:
        return pd.DataFrame(columns=["period", "sentiment", "count"])
    data["period"] = data[date_column].dt.to_period("M").astype(str)
    return data.groupby(["period", label_column]).size().reset_index(name="count")


def top_keywords(texts: list[str], top_n: int = 15, negative_only: bool = False) -> list[tuple[str, int]]:
    """Extract high-frequency keywords for insight cards."""
    tokens: list[str] = []
    for text in texts:
        cleaned = clean_text(text, remove_stopwords=True)
        for token in cleaned.split():
            if len(token) <= 2 or token in BASIC_STOPWORDS:
                continue
            if negative_only and token not in NEGATIVE_TERMS:
                continue
            tokens.append(token)
    return Counter(tokens).most_common(top_n)


def business_recommendations(df: pd.DataFrame, label_column: str = "sentiment") -> list[str]:
    """Create business recommendations from sentiment mix."""
    if label_column not in df.columns or df.empty:
        return ["Upload review data to generate recommendations."]
    distribution = sentiment_distribution(df, label_column=label_column)
    pct_map = dict(zip(distribution["sentiment"], distribution["percentage"]))
    negative_pct = float(pct_map.get("negative", 0))
    positive_pct = float(pct_map.get("positive", 0))

    recs = []
    if negative_pct >= 35:
        recs.append("Prioritize negative review triage: the negative sentiment share is high enough to affect retention and brand trust.")
    if positive_pct >= 60:
        recs.append("Amplify positive themes in marketing: satisfied customers are providing reusable proof points.")
    if 20 <= negative_pct < 35:
        recs.append("Create a weekly voice-of-customer review loop for product and support teams.")
    if not recs:
        recs.append("Maintain monitoring and continue collecting feedback for stronger trend analysis.")
    return recs
