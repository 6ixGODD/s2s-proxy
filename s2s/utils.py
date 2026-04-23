from __future__ import annotations

import datetime


def backoff(attempt: int, *, base: float = 1.0, cap: float = 30.0) -> float:
    """Exponential backoff capped at *cap* seconds."""
    return min(base * (2**attempt), cap)


def utcnow() -> datetime.datetime:
    """Get the current UTC time."""
    return datetime.datetime.now(datetime.UTC)
