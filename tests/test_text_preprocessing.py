from src.text_preprocessing import clean_text


def test_clean_text_removes_html_and_urls():
    text = "<b>I LOVE this!</b> Visit https://example.com now!!!"
    cleaned = clean_text(text)
    assert "<b>" not in cleaned
    assert "url" in cleaned
    assert "love" in cleaned


def test_clean_text_handles_none():
    assert clean_text(None) == ""
