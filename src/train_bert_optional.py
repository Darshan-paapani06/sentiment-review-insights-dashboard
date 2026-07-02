"""Optional BERT fine-tuning entrypoint.

This file is intentionally written as a practical template. Use it in Google Colab/Kaggle/GPU runtime
for large datasets such as IMDB 50K. It is not required for the default Streamlit demo.
"""
from __future__ import annotations


def main() -> None:
    print(
        "Optional BERT fine-tuning template. Recommended path:\n"
        "1. Load a labeled CSV with columns: review, sentiment\n"
        "2. Tokenize using AutoTokenizer.from_pretrained('distilbert-base-uncased')\n"
        "3. Train AutoModelForSequenceClassification with Trainer\n"
        "4. Save model to models/bert_sentiment_model/\n"
        "5. Use src.bert_pipeline.OptionalBertSentimentAnalyzer for inference."
    )


if __name__ == "__main__":
    main()
