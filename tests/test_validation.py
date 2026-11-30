"""Tests for the shared input checks."""

import numpy as np
import pytest

from travorder.validation import require_finite, require_integer, require_probability


@pytest.mark.parametrize("value", [5, 2, np.int64(7)])
def test_valid_integers_are_accepted(value):
    require_integer(value, "Value", 2)


@pytest.mark.parametrize("value", [1, -3, 2.5, "3", None, True, np.bool_(True)])
def test_invalid_integers_are_rejected(value):
    with pytest.raises(ValueError, match="Value"):
        require_integer(value, "Value", 2)


@pytest.mark.parametrize("value", [0, 1, 0.5, np.float64(0.3)])
def test_valid_probabilities_are_accepted(value):
    require_probability(value, "Rate")


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf"), True, "0.5", None])
def test_invalid_probabilities_are_rejected(value):
    with pytest.raises(ValueError, match="Rate"):
        require_probability(value, "Rate")


@pytest.mark.parametrize("value", [0, -4.5, 12, np.float64(1.5)])
def test_finite_numbers_are_accepted(value):
    require_finite(value, "Cost")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), True, "1.0", None])
def test_non_finite_values_are_rejected(value):
    with pytest.raises(ValueError, match="Cost"):
        require_finite(value, "Cost")


def test_numpy_boolean_is_not_a_probability():
    with pytest.raises(ValueError):
        require_probability(np.bool_(True), "Rate")


def test_numpy_boolean_is_not_a_finite_number():
    with pytest.raises(ValueError):
        require_finite(np.bool_(False), "Cost")


def test_negative_infinity_is_not_a_probability():
    with pytest.raises(ValueError):
        require_probability(float("-inf"), "Rate")
