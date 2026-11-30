"""Genetic operators for distance-ranked chromosomes."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral

import numpy as np

from travorder.encoding import (
    gene_upper_bounds,
    validate_chromosome,
)


def random_chromosome(
    city_count: int,
    rng: np.random.Generator,
) -> list[int]:
    """Generate a uniformly sampled valid chromosome."""
    bounds = gene_upper_bounds(city_count)

    return [int(rng.integers(1, int(bound) + 1)) for bound in bounds]


def initialize_population(
    city_count: int,
    population_size: int,
    rng: np.random.Generator,
) -> list[list[int]]:
    """Generate a population of valid chromosomes."""
    gene_upper_bounds(city_count)

    if (
        not isinstance(population_size, Integral)
        or isinstance(population_size, (bool, np.bool_))
        or population_size < 1
    ):
        raise ValueError("Population size must be a positive integer.")

    return [random_chromosome(city_count, rng) for _ in range(population_size)]


def single_point_crossover(
    parent_a: Sequence[int],
    parent_b: Sequence[int],
    rng: np.random.Generator,
    *,
    cut_point: int | None = None,
) -> tuple[list[int], list[int]]:
    """Produce two valid children by exchanging parent suffixes."""
    city_count = len(parent_a) + 1

    validate_chromosome(parent_a, city_count)
    validate_chromosome(parent_b, city_count)

    a = list(parent_a)
    b = list(parent_b)

    chromosome_length = len(a)

    # A single-gene chromosome cannot be split.
    if chromosome_length == 1 and cut_point is None:
        return a, b

    if cut_point is None:
        cut_point = int(rng.integers(1, chromosome_length))

    if (
        not isinstance(cut_point, Integral)
        or isinstance(cut_point, (bool, np.bool_))
        or not 1 <= cut_point < chromosome_length
    ):
        raise ValueError("Crossover cut point is out of bounds.")

    child_a = a[:cut_point] + b[cut_point:]
    child_b = b[:cut_point] + a[cut_point:]

    return child_a, child_b


def bounded_mutation(
    chromosome: Sequence[int],
    rng: np.random.Generator,
    *,
    position: int | None = None,
) -> list[int]:
    """Replace one mutable gene with a different valid rank."""
    city_count = len(chromosome) + 1

    validate_chromosome(chromosome, city_count)

    bounds = gene_upper_bounds(city_count)
    mutated = list(chromosome)

    # Exclude positions whose only permissible value is 1.
    mutable_positions = [index for index, bound in enumerate(bounds) if bound > 1]

    # A two-city problem has no mutable genes.
    if not mutable_positions and position is None:
        return mutated

    if position is None:
        position = int(rng.choice(mutable_positions))

    if (
        not isinstance(position, Integral)
        or isinstance(position, (bool, np.bool_))
        or position not in mutable_positions
    ):
        raise ValueError("Mutation position is not mutable.")

    current_value = mutated[position]
    upper_bound = int(bounds[position])

    alternatives = [rank for rank in range(1, upper_bound + 1) if rank != current_value]

    mutated[position] = int(rng.choice(alternatives))

    return mutated
