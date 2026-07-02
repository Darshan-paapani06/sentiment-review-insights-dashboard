from src.data_loader import load_reviews
from src.insights import business_recommendations, sentiment_distribution, top_keywords


def test_sentiment_distribution_counts_sample_data():
    df = load_reviews(sample=True)
    distribution = sentiment_distribution(df)
    assert set(distribution["sentiment"]).issuperset({"positive", "negative"})
    assert distribution["count"].sum() == len(df)


def test_keywords_and_recommendations():
    df = load_reviews(sample=True)
    keywords = top_keywords(df["review"].tolist(), top_n=5)
    recommendations = business_recommendations(df)
    assert len(keywords) > 0
    assert len(recommendations) > 0
