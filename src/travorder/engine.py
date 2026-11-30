"""Genetic algorithm components for distance-ranked chromosomes."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral

import numpy as np

from travorder.encoding import decode
from travorder.problem import TspInstance


def evaluate_population(
    instance: TspInstance,
    population: Sequence[Sequence[int]],
) -> np.ndarray:
    """Return the round-trip length of every chromosome (lower is better)."""
    if len(population) == 0:
        raise ValueError("Population must contain at least one chromosome.")

    return np.array(
        [instance.route_length(decode(instance, chromosome)) for chromosome in population]
    )


def tournament_selection(
    costs: np.ndarray,
    tournament_size: int,
    rng: np.random.Generator,
) -> int:
    """Return the lowest-cost individual among random contestants."""
    costs = np.asarray(costs, dtype=float)

    if costs.ndim != 1 or costs.size == 0:
        raise ValueError("Costs must be a non-empty one-dimensional array.")

    if not np.all(np.isfinite(costs)):
        raise ValueError("All costs must be finite.")

    if (
        not isinstance(tournament_size, Integral)
        or isinstance(tournament_size, (bool, np.bool_))
        or not 1 <= tournament_size <= len(costs)
    ):
        raise ValueError(f"Tournament size must be an integer from 1 to {len(costs)}.")

    contestants = rng.choice(
        len(costs),
        size=tournament_size,
        replace=False,
    )

    return int(contestants[np.argmin(costs[contestants])])


def select_elites(
    population: Sequence[Sequence[int]],
    costs: np.ndarray,
    elite_count: int,
) -> tuple[list[list[int]], np.ndarray]:
    """Return copies of the best chromosomes and their existing costs."""
    costs = np.asarray(costs, dtype=float)

    if len(population) == 0:
        raise ValueError("Population must not be empty.")

    if costs.shape != (len(population),):
        raise ValueError("Each chromosome must have exactly one cost.")

    if not np.all(np.isfinite(costs)):
        raise ValueError("All costs must be finite.")

    if (
        not isinstance(elite_count, Integral)
        or isinstance(elite_count, (bool, np.bool_))
        or not 0 <= elite_count < len(population)
    ):
        raise ValueError("Elite count must be between zero and population size minus one.")

    elite_indices = np.argsort(
        costs,
        kind="stable",
    )[:elite_count]

    elites = [list(population[index]) for index in elite_indices]

    elite_costs = costs[elite_indices].copy()

    return elites, elite_costs
