"""Small input checks shared across TravOrder modules."""

from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np


def require_integer(value: object, label: str, minimum: int) -> None:
    """Require a true integer (not a bool) that is at least `minimum`."""
    if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)) or value < minimum:
        raise ValueError(f"{label} must be an integer of at least {minimum}.")


def require_probability(value: object, label: str) -> None:
    """Require a finite real number from 0 to 1."""
    if (
        not isinstance(value, Real)
        or isinstance(value, (bool, np.bool_))
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"{label} must be a finite number between 0 and 1.")


def require_finite(value: object, label: str) -> None:
    """Require a finite real number."""
    if (
        not isinstance(value, Real)
        or isinstance(value, (bool, np.bool_))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{label} must be a finite number.")
