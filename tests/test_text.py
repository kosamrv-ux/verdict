from src.text import clean_text


def test_lowercases_and_collapses_whitespace():
    assert clean_text("  GREAT   Phone ") == "great phone"


def test_strips_urls_numbers_and_punctuation():
    assert clean_text("Buy now at http://x.io for $300!!!") == "buy now at for"


def test_handles_empty_and_symbol_only():
    assert clean_text("") == ""
    assert clean_text("$$$ 123 !!!") == ""
