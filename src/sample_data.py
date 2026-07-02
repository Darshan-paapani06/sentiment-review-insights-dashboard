"""Create a compact sample review dataset for offline demos and tests."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

SAMPLE_REVIEWS = [
    {"review": "The headphones are excellent. Battery lasts all day and the sound is clean.", "sentiment": "positive", "rating": 5, "product": "Headphones", "date": "2024-01-04"},
    {"review": "Terrible delivery experience. The package arrived broken and support ignored me.", "sentiment": "negative", "rating": 1, "product": "Headphones", "date": "2024-01-05"},
    {"review": "The laptop is fast, lightweight, and perfect for college assignments.", "sentiment": "positive", "rating": 5, "product": "Laptop", "date": "2024-01-08"},
    {"review": "The charger stopped working in two days. Very disappointing quality.", "sentiment": "negative", "rating": 1, "product": "Charger", "date": "2024-01-10"},
    {"review": "Camera quality is better than expected and low light photos look good.", "sentiment": "positive", "rating": 4, "product": "Smartphone", "date": "2024-01-13"},
    {"review": "App keeps crashing after the latest update. I cannot complete checkout.", "sentiment": "negative", "rating": 2, "product": "Mobile App", "date": "2024-01-14"},
    {"review": "The shoes fit well and feel comfortable for long walks.", "sentiment": "positive", "rating": 4, "product": "Shoes", "date": "2024-02-01"},
    {"review": "The size chart is wrong and the return process is slow.", "sentiment": "negative", "rating": 2, "product": "Shoes", "date": "2024-02-04"},
    {"review": "Customer support solved my issue within minutes. Really happy with the service.", "sentiment": "positive", "rating": 5, "product": "Service", "date": "2024-02-08"},
    {"review": "Refund is still pending after three weeks. This is frustrating.", "sentiment": "negative", "rating": 1, "product": "Service", "date": "2024-02-11"},
    {"review": "The smartwatch UI is smooth and health tracking looks accurate.", "sentiment": "positive", "rating": 4, "product": "Smartwatch", "date": "2024-03-02"},
    {"review": "Notifications are delayed and the strap caused skin irritation.", "sentiment": "negative", "rating": 2, "product": "Smartwatch", "date": "2024-03-05"},
    {"review": "Great value for money. I would recommend this to friends.", "sentiment": "positive", "rating": 5, "product": "Speaker", "date": "2024-03-09"},
    {"review": "Sound is noisy at high volume and bluetooth disconnects often.", "sentiment": "negative", "rating": 2, "product": "Speaker", "date": "2024-03-12"},
    {"review": "The course content is clear, practical, and beginner friendly.", "sentiment": "positive", "rating": 5, "product": "Course", "date": "2024-04-01"},
    {"review": "Videos are outdated and the exercises do not match the lectures.", "sentiment": "negative", "rating": 2, "product": "Course", "date": "2024-04-05"},
    {"review": "Clean packaging, quick setup, and reliable daily performance.", "sentiment": "positive", "rating": 4, "product": "Router", "date": "2024-04-08"},
    {"review": "Internet drops every night and the device becomes very hot.", "sentiment": "negative", "rating": 1, "product": "Router", "date": "2024-04-10"},
    {"review": "The new feature is useful and saves a lot of time.", "sentiment": "positive", "rating": 4, "product": "SaaS Tool", "date": "2024-05-01"},
    {"review": "Pricing changed without proper notice. I am cancelling my plan.", "sentiment": "negative", "rating": 1, "product": "SaaS Tool", "date": "2024-05-03"},
]


def build_sample_dataframe() -> pd.DataFrame:
    """Return the built-in sample review dataset."""
    return pd.DataFrame(SAMPLE_REVIEWS)


def write_sample_csv(path: str | Path) -> Path:
    """Write the sample dataset to disk and return the path."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    build_sample_dataframe().to_csv(output_path, index=False)
    return output_path
