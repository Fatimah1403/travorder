"""Measurements derived from the histories that a run records."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from travorder.validation import (
    require_finite,
    require_integer,
    require_probability,
)

# Relative tolerance for negligible differences below the exact optimum.
GAP_TOLERANCE = 1e-9


def generations_until_diversity_at_most(
    diversity_history: Sequence[float] | np.ndarray,
    threshold: float,
) -> int | None:
    """Return the first generation reaching the diversity threshold.

    Diversity is the number of distinct chromosomes divided by the
    population size. Generation 0 represents the initial population.

    Return None if the threshold is never reached. Later recovery
    does not change the first qualifying generation.
    """
    require_probability(threshold, "Threshold")

    diversity = np.asarray(diversity_history, dtype=float)

    if diversity.ndim != 1 or diversity.size == 0:
        raise ValueError("Diversity history must be a non-empty sequence.")

    if not np.isfinite(diversity).all() or np.any(diversity <= 0) or np.any(diversity > 1):
        raise ValueError("Diversity values must lie in (0, 1].")

    reached = np.flatnonzero(diversity <= threshold)

    return int(reached[0]) if reached.size else None


def best_cost_at_evaluation(
    best_cost_history: Sequence[float] | np.ndarray,
    evaluation: int,
) -> float:
    """Return the best cost found within the first evaluation count.

    The history stores the best-so-far cost after every fitness
    evaluation. Evaluation counts start at 1.

    If the requested evaluation exceeds the recorded run length,
    carry forward the final known best cost.
    """
    require_integer(evaluation, "Evaluation", 1)

    costs = np.asarray(best_cost_history, dtype=float)

    if costs.ndim != 1 or costs.size == 0:
        raise ValueError("Best-cost history must be a non-empty sequence.")

    if not np.isfinite(costs).all() or np.any(costs <= 0):
        raise ValueError("Best-cost history must contain finite positive costs.")

    if np.any(np.diff(costs) > 0):
        raise ValueError("Best-cost history must be non-increasing.")

    index = min(evaluation, costs.size) - 1

    return float(costs[index])


def optimality_gap_percent(
    cost: float,
    optimum: float,
) -> float:
    """Return the percentage by which a cost exceeds the exact optimum.

    Negligible negative gaps caused by floating-point rounding are
    treated as zero. Substantially negative gaps indicate an error.
    """
    require_finite(cost, "Cost")
    require_finite(optimum, "Optimum")

    if cost <= 0 or optimum <= 0:
        raise ValueError("Cost and optimum must be positive.")

    gap = (float(cost) - float(optimum)) / float(optimum)

    if gap < -GAP_TOLERANCE:
        raise ValueError("A cost cannot be below the exact optimum.")

    percentage = 100.0 * max(gap, 0.0)

    require_finite(percentage, "Optimality gap")

    return percentage
