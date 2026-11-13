"""Shared validation helpers for user-supplied analysis settings."""

from __future__ import annotations

import math


def _require_integer(value: object, name: str, minimum: int) -> int:
    """Validate a finite integer at or above ``minimum``."""
    qualifier = "positive" if minimum else "non-negative"
    message = f"{name} must be a {qualifier} finite integer."
    if isinstance(value, bool):
        raise ValueError(message)
    try:
        numeric = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not math.isfinite(numeric) or numeric < minimum or not numeric.is_integer():
        raise ValueError(message)
    return int(numeric)


def require_positive_integer(value: object, name: str) -> int:
    """Return a positive integer value, rejecting non-finite or fractional input."""
    return _require_integer(value, name, minimum=1)


def require_non_negative_integer(value: object, name: str) -> int:
    """Return a non-negative integer value, rejecting invalid input."""
    return _require_integer(value, name, minimum=0)
