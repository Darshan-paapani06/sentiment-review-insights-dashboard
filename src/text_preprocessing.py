"""Text cleaning utilities for review and social media sentiment analysis."""
from __future__ import annotations

import html
import re
from typing import Iterable

BASIC_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for", "from",
    "has", "have", "had", "he", "her", "his", "i", "in", "is", "it", "its", "me",
    "my", "of", "on", "or", "our", "she", "that", "the", "their", "them", "they",
    "this", "to", "was", "were", "with", "you", "your", "we", "will", "would", "not",
}

CONTRACTIONS = {
    "can't": "cannot",
    "won't": "will not",
    "n't": " not",
    "i'm": "i am",
    "it's": "it is",
    "that's": "that is",
    "what's": "what is",
    "there's": "there is",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are",
    "i've": "i have",
    "we've": "we have",
    "they've": "they have",
    "i'd": "i would",
    "you'd": "you would",
    "i'll": "i will",
    "you'll": "you will",
}


def expand_contractions(text: str) -> str:
    """Expand common English contractions to improve keyword consistency."""
    lowered = text.lower()
    for short, full in CONTRACTIONS.items():
        lowered = lowered.replace(short, full)
    return lowered


def clean_text(text: object, remove_stopwords: bool = False) -> str:
    """Clean raw review/tweet text.

    Parameters
    ----------
    text:
        Raw text value. Non-string inputs are safely converted.
    remove_stopwords:
        Whether to remove a compact built-in stopword list.
    """
    if text is None:
        return ""
    text = html.unescape(str(text))
    text = expand_contractions(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"@[A-Za-z0-9_]+", " USER ", text)
    text = re.sub(r"#[A-Za-z0-9_]+", lambda match: " " + match.group(0)[1:] + " ", text)
    text = re.sub(r"[^a-zA-Z0-9!?]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()

    if remove_stopwords:
        tokens = [token for token in text.split() if token not in BASIC_STOPWORDS]
        text = " ".join(tokens)
    return text


def clean_corpus(texts: Iterable[object], remove_stopwords: bool = False) -> list[str]:
    """Clean a sequence of text values."""
    return [clean_text(text, remove_stopwords=remove_stopwords) for text in texts]
