# Sentiment Analysis on Social Media / Reviews

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![NLP](https://img.shields.io/badge/NLP-Sentiment%20Analysis-green)
![Model](https://img.shields.io/badge/Model-TF--IDF%20%7C%20BERT%20Optional-purple)
![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-red)
![API](https://img.shields.io/badge/API-FastAPI-teal)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A production-style NLP project that classifies customer reviews, tweets, and feedback messages into sentiment categories, then converts the predictions into dashboard insights for product, marketing, and customer-success teams.

The project is intentionally built in two layers:

1. **Lightweight production layer** using TF-IDF + Logistic Regression / Naive Bayes / Linear SVM for fast local execution.
2. **Advanced learning layer** with an optional BERT/DistilBERT path for transformer-based sentiment modeling.

---
<img width="1365" height="639" alt="Screenshot 2026-07-02 233435" src="https://github.com/user-attachments/assets/096998a3-1299-4663-91b9-4e17ebf0082b" />
<img width="1362" height="628" alt="Screenshot 2026-07-02 233407" src="https://github.com/user-attachments/assets/f338db3d-3fe9-429e-8a8e-d41bcf6510ad" />
<img width="1358" height="632" alt="Screenshot 2026-07-02 233423" src="https://github.com/user-attachments/assets/60851293-01a7-4a2d-81fd-278bef709706" />

## Executive Summary

Organizations receive thousands of customer reviews, support messages, tweets, and product comments every month. Manually reading every message is slow, inconsistent, and difficult to scale. This project solves that problem by building a sentiment analysis system that can:

- Classify text as **positive** or **negative**.
- Score confidence for live review inputs.
- Analyze uploaded review datasets.
- Visualize sentiment distribution and trends.
- Surface negative feedback signals and business recommendations.
- Expose predictions through both a **Streamlit dashboard** and a **FastAPI endpoint**.

> **Resume line:** Built a sentiment analysis pipeline on 50K+ product/review-style text using TF-IDF with optional BERT extension, visualized through an interactive insights dashboard.

---

## Business Problem

Customer feedback is often scattered across multiple channels such as product reviews, social media posts, support tickets, survey responses, and app-store comments. The business challenge is not just classifying text. The actual goal is to help teams answer:

- Are customers becoming more positive or more negative over time?
- Which products are generating negative feedback?
- What words or issues appear most often in dissatisfied reviews?
- Which messages require urgent human follow-up?
- How can product and marketing teams convert feedback into action?

This repository presents the complete workflow from raw text to model prediction to stakeholder-facing insights.

---

## Key Features

| Capability | Description |
|---|---|
| Text preprocessing | Cleans HTML, URLs, mentions, hashtags, contractions, and noisy characters. |
| Classical NLP models | Supports Logistic Regression, Multinomial Naive Bayes, and Linear SVM. |
| TF-IDF vectorization | Converts review text into machine-learning-ready numerical features. |
| Optional BERT path | Includes a transformer scaffold for advanced fine-tuning/inference. |
| Streamlit dashboard | Interactive UI for live prediction, batch upload, charts, and insights. |
| FastAPI service | REST endpoint for production-style inference. |
| Batch prediction | Upload CSV/XLSX files and download predictions. |
| Business recommendations | Converts sentiment mix into actionable next steps. |
| Tests and CI | Includes unit tests and GitHub Actions workflow. |

---

## Tech Stack

| Layer | Tools |
|---|---|
| Language | Python |
| Data processing | Pandas, NumPy |
| NLP | Regex cleaning, TF-IDF, optional Transformers |
| ML | Scikit-learn |
| Models | Logistic Regression, Naive Bayes, Linear SVM, optional BERT/DistilBERT |
| Dashboard | Streamlit, Plotly |
| API | FastAPI, Uvicorn |
| Testing | Pytest |
| Packaging | Docker, GitHub Actions |

---

## Dataset Options

The repository ships with a compact built-in sample dataset for immediate offline testing.

For a larger portfolio run, use the **Stanford Large Movie Review Dataset / IMDB dataset**, which contains 25,000 labeled train reviews and 25,000 labeled test reviews. It is a strong public benchmark for binary sentiment classification.

- Stanford dataset page: `https://ai.stanford.edu/~amaas/data/sentiment/`
- Direct download: `https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz`
- Hugging Face mirror: `https://huggingface.co/datasets/stanfordnlp/imdb`

You can also use any product-review or tweet dataset as long as it has a text column such as `review`, `text`, `comment`, `tweet`, or `message`.

---

## System Architecture

![Architecture](assets/architecture.svg)

```mermaid
flowchart LR
    A[Review / Tweet Dataset] --> B[Data Normalization]
    B --> C[Text Cleaning]
    C --> D[TF-IDF Vectorization]
    D --> E[Model Training]
    E --> F[Sentiment Classifier]
    F --> G[Batch Predictions]
    F --> H[Live Text Prediction]
    G --> I[Streamlit Insights Dashboard]
    H --> I
    I --> J[Sentiment Trends]
    I --> K[Keyword Signals]
    I --> L[Business Recommendations]

    subgraph Optional Advanced Track
        M[BERT / DistilBERT Fine-tuning]
        M --> F
    end
```

---

## Algorithm Explanation

### 1. Text Cleaning

Raw reviews often contain HTML tags, URLs, mentions, emojis, punctuation noise, and inconsistent casing. The preprocessing layer normalizes the text so the model sees cleaner patterns.

Example:

```text
Raw:     <b>I LOVE this product!</b> Visit https://example.com
Cleaned: i love this product url
```

### 2. TF-IDF Vectorization

TF-IDF means **Term Frequency - Inverse Document Frequency**.

In simple words:

- A word gets a higher score when it appears often in one review.
- A word gets a lower score when it appears everywhere and is not very informative.
- This helps the model focus on meaningful words such as `excellent`, `broken`, `refund`, `slow`, or `comfortable`.

### 3. Sentiment Classifier

After TF-IDF converts text into numerical features, a classifier learns patterns associated with positive and negative feedback.

Supported models:

| Model | Why it is useful |
|---|---|
| Logistic Regression | Strong baseline, interpretable, fast. |
| Naive Bayes | Classic NLP baseline, works well with sparse word features. |
| Linear SVM | Often strong for text classification with high-dimensional features. |
| BERT / DistilBERT | Advanced transformer option for context-aware sentiment modeling. |

---

## Animated Algorithm Walkthrough

![Animated Algorithm](assets/animated_algorithm.svg)

```mermaid
flowchart TD
    A[Raw review text] --> B[Clean HTML, URLs, mentions, noise]
    B --> C[Tokenize words and n-grams]
    C --> D[Compute TF-IDF weight]
    D --> E[Train sentiment classifier]
    E --> F[Predict positive / negative]
    F --> G[Return confidence and insight category]
```

---

## Project Structure

```text
sentiment-review-insights-dashboard/
│
├── app/
│   └── streamlit_app.py
│
├── api/
│   └── main.py
│
├── assets/
│   ├── architecture.svg
│   ├── architecture.mmd
│   ├── animated_algorithm.svg
│   └── algorithm_flow.mmd
│
├── data/
│   ├── sample_reviews.csv
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│   └── 01_sentiment_analysis_experiment.ipynb
│
├── reports/
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── text_preprocessing.py
│   ├── model_training.py
│   ├── predict.py
│   ├── insights.py
│   ├── visualization.py
│   ├── bert_pipeline.py
│   └── train_bert_optional.py
│
├── tests/
│   ├── test_data_loader.py
│   ├── test_insights.py
│   ├── test_text_preprocessing.py
│   └── test_training_prediction.py
│
├── Dockerfile
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/sentiment-review-insights-dashboard.git
cd sentiment-review-insights-dashboard
```

### 2. Create virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

macOS/Linux:

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the starter model

```bash
python -m src.model_training --sample
```

### 5. Run the dashboard

```bash
streamlit run app/streamlit_app.py
```

Open:

```text
http://localhost:8501
```

---

## Run the FastAPI Service

```bash
uvicorn api.main:app --reload
```

API docs:

```text
http://127.0.0.1:8000/docs
```

Example request:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"The product is useful but the latest update keeps crashing.\"}"
```

---

## Train on Your Own Dataset

Prepare a CSV/XLSX file with one text column and optionally a sentiment/rating column.

Accepted text columns:

```text
review, text, content, comment, tweet, message
```

Accepted label columns:

```text
sentiment, label, target, class
```

Train:

```bash
python -m src.model_training --file data/raw/your_reviews.csv --model-type logistic_regression
```

Other supported model types:

```bash
python -m src.model_training --file data/raw/your_reviews.csv --model-type naive_bayes
python -m src.model_training --file data/raw/your_reviews.csv --model-type linear_svm
```

---

## Optional BERT Extension

The base repository is designed to run quickly on a normal laptop. For a stronger advanced portfolio story, use the optional transformer track in a GPU runtime.

Install optional packages:

```bash
pip install transformers torch
```

Run the template:

```bash
python -m src.train_bert_optional
```

Recommended BERT roadmap:

1. Load IMDB 50K or product-review dataset.
2. Tokenize using `distilbert-base-uncased`.
3. Fine-tune `AutoModelForSequenceClassification`.
4. Save the model to `models/bert_sentiment_model/`.
5. Add a model-selection dropdown in Streamlit.

---

## Evaluation Metrics

The project reports:

- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Confusion matrix
- Per-class classification report

Example metric output is saved to:

```text
reports/metrics.json
```

---

## Dashboard Preview Sections

The Streamlit dashboard contains:

| Section | Purpose |
|---|---|
| Live sentiment prediction | Test a single review/tweet instantly. |
| Dataset overview | Understand total reviews, labels, products, and review length. |
| Sentiment distribution | See positive vs negative review share. |
| Product sentiment | Compare sentiment by product/category. |
| Sentiment trend | Track sentiment changes by month. |
| Batch prediction | Score uploaded datasets and download predictions. |
| Keyword insights | Identify common themes and negative feedback signals. |
| Business recommendations | Convert analysis into actions. |

---

## Testing

Run all tests:

```bash
pytest
```

Expected result:

```text
7 passed
```

---

## Docker

Build and run:

```bash
docker build -t sentiment-review-insights .
docker run -p 8501:8501 sentiment-review-insights
```

---

## GitHub Repository Setup

Recommended repository name:

```text
sentiment-review-insights-dashboard
```

Recommended GitHub description:

```text
NLP sentiment analysis dashboard for product reviews and social media text using TF-IDF, optional BERT, Streamlit, and FastAPI.
```

Recommended topics:

```text
sentiment-analysis, nlp, machine-learning, tfidf, bert, streamlit, fastapi, scikit-learn, product-analytics, customer-feedback
```

---

## Resume Bullets

- Built an NLP sentiment analysis pipeline for customer reviews using TF-IDF and machine-learning classifiers, with an optional BERT extension path.
- Developed an interactive Streamlit dashboard to visualize sentiment distribution, product-level trends, keyword signals, and business recommendations.
- Exposed real-time sentiment inference through a FastAPI REST endpoint for production-style integration.
- Implemented automated tests, Docker support, and GitHub Actions CI for maintainable project delivery.

---

## LinkedIn Post Caption

I built a Sentiment Analysis Dashboard that classifies customer reviews and social media-style text into positive or negative sentiment, then converts the results into business insights.

The project includes text preprocessing, TF-IDF feature extraction, ML model training, live predictions, batch CSV scoring, trend charts, keyword analysis, a Streamlit dashboard, and a FastAPI inference endpoint.

This was a practical NLP project focused not only on model accuracy, but also on how product, marketing, and customer-success teams can use sentiment signals to make better decisions.

Tech stack: Python, Pandas, Scikit-learn, TF-IDF, Streamlit, Plotly, FastAPI, Pytest, Docker.

---

## Future Enhancements

- Fine-tune DistilBERT/BERT on a large product-review dataset.
- Add neutral sentiment and emotion classification.
- Add aspect-based sentiment analysis for delivery, pricing, quality, support, and usability.
- Add real-time Twitter/X or Reddit ingestion where API access is available.
- Deploy the API on Render/Fly.io and dashboard on Streamlit Community Cloud.
- Add Power BI export for executive dashboards.

---

## Author

**Darshan Paapani**  
AIML / Data Science Portfolio Project  
Focus Area: Natural Language Processing, Sentiment Analytics, Dashboarding, and ML Deployment
