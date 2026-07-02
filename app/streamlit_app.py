"""Streamlit dashboard for sentiment analysis and review insights."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.config import METRICS_PATH, TRAINED_MODEL_PATH
from src.data_loader import load_reviews, normalize_review_dataframe
from src.insights import business_recommendations, sentiment_distribution, top_keywords
from src.model_training import train_sentiment_model
from src.predict import predict_dataframe, predict_sentiment
from src.visualization import plot_product_sentiment, plot_sentiment_distribution, plot_sentiment_trend

st.set_page_config(page_title="Sentiment Review Insights", page_icon="💬", layout="wide")
st.title("💬 Sentiment Analysis on Social Media / Reviews")
st.caption("NLP dashboard for classifying customer feedback and converting sentiment into business insights.")

with st.sidebar:
    st.header("Project Controls")
    mode = st.radio("Choose data source", ["Built-in sample", "Upload CSV/XLSX"], index=0)
    st.markdown("---")
    st.subheader("Model")
    model_type = st.selectbox("Model type", ["logistic_regression", "naive_bayes", "linear_svm"], index=0)
    if st.button("Train / refresh model"):
        with st.spinner("Training sentiment model..."):
            train_sentiment_model(sample=True, model_type=model_type)
        st.success("Model trained successfully.")

uploaded_file = None
if mode == "Upload CSV/XLSX":
    uploaded_file = st.file_uploader("Upload review dataset", type=["csv", "xlsx", "xls"])

try:
    if uploaded_file is not None:
        raw_df = pd.read_excel(uploaded_file) if uploaded_file.name.endswith((".xlsx", ".xls")) else pd.read_csv(uploaded_file)
        df = normalize_review_dataframe(raw_df)
    else:
        df = load_reviews(sample=True)
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.stop()

if not TRAINED_MODEL_PATH.exists():
    with st.spinner("Creating a starter model from sample data..."):
        train_sentiment_model(sample=True, model_type=model_type)

st.subheader("Live sentiment prediction")
input_text = st.text_area(
    "Paste a review, tweet, or customer message",
    value="The app is useful, but the latest update keeps crashing during payment.",
    height=110,
)
if st.button("Analyze text"):
    result = predict_sentiment(input_text)
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted sentiment", result["sentiment"].title())
    c2.metric("Confidence", f"{result['confidence']:.0%}")
    c3.metric("Priority", result["risk_level"])
    with st.expander("Cleaned model input"):
        st.write(result["clean_text"])

st.markdown("---")
st.subheader("Dataset overview")

summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)
summary_col1.metric("Reviews", f"{len(df):,}")
summary_col2.metric("Known sentiments", f"{df['sentiment'].isin(['positive', 'negative']).sum():,}")
summary_col3.metric("Products", f"{df['product'].nunique():,}")
summary_col4.metric("Avg. review length", f"{df['review_length'].mean():.0f} chars")

if df["sentiment"].isin(["positive", "negative"]).any():
    chart_col1, chart_col2 = st.columns(2)
    chart_col1.plotly_chart(plot_sentiment_distribution(df), use_container_width=True)
    chart_col2.plotly_chart(plot_product_sentiment(df), use_container_width=True)
    st.plotly_chart(plot_sentiment_trend(df), use_container_width=True)
else:
    st.info("Uploaded dataset has no labels. Use prediction mode to classify it.")

st.subheader("Batch prediction")
if st.button("Predict sentiment for loaded dataset"):
    predictions = predict_dataframe(df, text_column="review")
    st.dataframe(predictions.head(50), use_container_width=True)
    csv = predictions.to_csv(index=False).encode("utf-8")
    st.download_button("Download predictions CSV", csv, "sentiment_predictions.csv", "text/csv")

st.subheader("Keyword insights")
negative_reviews = df[df["sentiment"].eq("negative")]["review"].tolist()
all_reviews = df["review"].tolist()
keywords_col1, keywords_col2 = st.columns(2)
keywords_col1.write("**Top review keywords**")
keywords_col1.dataframe(pd.DataFrame(top_keywords(all_reviews, top_n=12), columns=["keyword", "count"]), use_container_width=True)
keywords_col2.write("**Negative feedback signals**")
keywords_col2.dataframe(pd.DataFrame(top_keywords(negative_reviews, top_n=12), columns=["keyword", "count"]), use_container_width=True)

st.subheader("Business recommendations")
for recommendation in business_recommendations(df):
    st.success(recommendation)

with st.expander("Model metrics"):
    if METRICS_PATH.exists():
        st.json(json.loads(METRICS_PATH.read_text()))
    else:
        st.write("Train the model to generate metrics.")

with st.expander("Preview dataset"):
    st.dataframe(df.head(100), use_container_width=True)
