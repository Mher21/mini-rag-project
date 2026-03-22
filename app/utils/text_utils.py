"""Text utilities"""


def normalize_text(s: str) -> str:
    return " ".join(s.split())
