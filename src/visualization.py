"""Plotly visualization helpers used by the Streamlit dashboard."""
from __future__ import annotations

import pandas as pd
import plotly.express as px

from src.insights import sentiment_distribution, sentiment_trend


def plot_sentiment_distribution(df: pd.DataFrame, label_column: str = "sentiment"):
    data = sentiment_distribution(df, label_column=label_column)
    return px.bar(data, x="sentiment", y="count", text="percentage", title="Sentiment Distribution")


def plot_sentiment_trend(df: pd.DataFrame, date_column: str = "date", label_column: str = "sentiment"):
    data = sentiment_trend(df, date_column=date_column, label_column=label_column)
    return px.line(data, x="period", y="count", color=label_column, markers=True, title="Sentiment Trend Over Time")


def plot_product_sentiment(df: pd.DataFrame, product_column: str = "product", label_column: str = "sentiment"):
    if product_column not in df.columns or label_column not in df.columns:
        return px.bar(title="Product Sentiment")
    data = df.groupby([product_column, label_column]).size().reset_index(name="count")
    return px.bar(data, x=product_column, y="count", color=label_column, barmode="group", title="Product-Level Sentiment")
