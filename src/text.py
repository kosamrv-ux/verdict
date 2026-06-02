"""Lightweight text normalisation used before vectorisation.

Kept as a standalone, picklable function so it can be embedded in the sklearn
TfidfVectorizer and travels with the serialized model.
"""

from __future__ import annotations

import re

_URL = re.compile(r"https?://\S+|www\.\S+")
_NUM = re.compile(r"\d+")
_NON_WORD = re.compile(r"[^a-z\s]")
_WS = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, drop URLs/numbers/punctuation and collapse whitespace."""
    text = text.lower()
    text = _URL.sub(" ", text)
    text = _NUM.sub(" ", text)
    text = _NON_WORD.sub(" ", text)
    return _WS.sub(" ", text).strip()
