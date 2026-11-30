"""Genetic algorithm components for distance-ranked chromosomes."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral, Real

import numpy as np

from travorder.encoding import decode, validate_chromosome
from travorder.operators import bounded_mutation, single_point_crossover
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


def _validate_probability(value: float, name: str) -> None:
    """Validate that a probability is a finite real number in [0, 1]."""
    if (
        not isinstance(value, Real)
        or isinstance(value, (bool, np.bool_))
        or not np.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"{name} must be a finite number between 0 and 1.")


def create_offspring(
    population: Sequence[Sequence[int]],
    costs: np.ndarray,
    offspring_count: int,
    tournament_size: int,
    crossover_rate: float,
    mutation_rate: float,
    rng: np.random.Generator,
) -> list[list[int]]:
    """Generate offspring using selection, crossover and bounded mutation."""
    if len(population) == 0:
        raise ValueError("Population must not be empty.")

    costs = np.asarray(costs, dtype=float)

    if costs.shape != (len(population),):
        raise ValueError("Each chromosome must have exactly one cost.")

    if not np.all(np.isfinite(costs)):
        raise ValueError("All costs must be finite.")

    if (
        not isinstance(offspring_count, Integral)
        or isinstance(offspring_count, (bool, np.bool_))
        or offspring_count < 0
    ):
        raise ValueError("Offspring count must be a non-negative integer.")

    if (
        not isinstance(tournament_size, Integral)
        or isinstance(tournament_size, (bool, np.bool_))
        or not 1 <= tournament_size <= len(population)
    ):
        raise ValueError("Tournament size must be within the population size.")

    _validate_probability(crossover_rate, "Crossover rate")
    _validate_probability(mutation_rate, "Mutation rate")

    # All chromosomes must represent the same number of cities.
    city_count = len(population[0]) + 1

    for chromosome in population:
        validate_chromosome(chromosome, city_count)

    offspring: list[list[int]] = []

    while len(offspring) < offspring_count:
        # Select two parents independently.
        first_index = tournament_selection(costs, tournament_size, rng)
        second_index = tournament_selection(costs, tournament_size, rng)

        parent_a = population[first_index]
        parent_b = population[second_index]

        # Apply crossover or create independent parent copies.
        if rng.random() < crossover_rate:
            child_a, child_b = single_point_crossover(
                parent_a,
                parent_b,
                rng,
            )
        else:
            child_a = list(parent_a)
            child_b = list(parent_b)

        # Apply mutation independently to each required child.
        for child in (child_a, child_b):
            if len(offspring) == offspring_count:
                break

            if rng.random() < mutation_rate:
                child = bounded_mutation(child, rng)

            offspring.append(child)

    return offspring
