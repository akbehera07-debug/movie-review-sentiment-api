"""Text cleaning shared by data preparation, training and the API."""
import html
import re

TAG = re.compile(r"</?[a-zA-Z][^>]*>")
SPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Decode HTML entities, drop tags and collapse whitespace."""
    text = html.unescape(text)
    text = TAG.sub(" ", text)
    return SPACE.sub(" ", text).strip()
