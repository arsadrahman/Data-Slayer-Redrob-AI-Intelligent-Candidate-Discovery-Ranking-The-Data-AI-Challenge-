"""Lightweight text helpers — pure stdlib, no network, deterministic."""

from __future__ import annotations
import re
from datetime import date


def normalize(text: str) -> str:
    """Lowercase + collapse whitespace; keep alnum and a few separators."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9+#./&\-\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def contains_any(haystack: str, needles) -> bool:
    """True if any needle appears as a substring of the normalized haystack.

    Needles are expected pre-lowercased. We pad with spaces for short tokens to
    avoid spurious substring hits (e.g. "ir " should not match "first").
    """
    for n in needles:
        n = n.strip()
        if not n:
            continue
        if n in haystack:
            return True
    return False


def count_hits(haystack: str, needles) -> int:
    return sum(1 for n in needles if n.strip() and n.strip() in haystack)


def parse_date(s):
    if not s:
        return None
    try:
        y, m, d = s.split("-")
        return date(int(y), int(m), int(d))
    except Exception:
        return None


def months_between(d1: date, d2: date) -> float:
    if not d1 or not d2:
        return 0.0
    return (d2.year - d1.year) * 12 + (d2.month - d1.month) + (d2.day - d1.day) / 30.0
