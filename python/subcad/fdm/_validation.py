"""Shared parameter validation helpers for subcad.fdm primitives."""

from __future__ import annotations

import math
from typing import Any


def validate_positive_float(value: Any, name: str) -> float:
    """Validate that *value* is a finite number strictly greater than 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number (> 0), got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be positive (> 0), got {value!r}")
    return fval


def validate_non_negative_float(value: Any, name: str) -> float:
    """Validate that *value* is a finite number >= 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative number (>= 0), got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be non-negative (>= 0), got {value!r}")
    return fval


def validate_int_min(value: Any, name: str, minimum: int) -> int:
    """Validate that *value* is an integer >= *minimum*."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return value
