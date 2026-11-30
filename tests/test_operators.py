"""Tests for distance-ranked genetic operators."""

import numpy as np
import pytest

from travorder.encoding import validate_chromosome
from travorder.operators import (
    bounded_mutation,
    initialize_population,
    random_chromosome,
    single_point_crossover,
)


@pytest.fixture
def rng():
    """Provide a reproducible random number generator."""
    return np.random.default_rng(42)


# Random chromosome generation


@pytest.mark.parametrize("city_count", [2, 4, 5, 10, 25, 50])
def test_random_chromosome_is_valid(city_count, rng):
    chromosome = random_chromosome(city_count, rng)

    validate_chromosome(chromosome, city_count)

    assert len(chromosome) == city_count - 1
    assert chromosome[-1] == 1


def test_random_chromosomes_are_reproducible():
    rng_a = np.random.default_rng(42)
    rng_b = np.random.default_rng(42)

    assert random_chromosome(10, rng_a) == random_chromosome(10, rng_b)


# Population initialization


def test_population_has_requested_size(rng):
    population = initialize_population(10, 100, rng)

    assert len(population) == 100

    for chromosome in population:
        validate_chromosome(chromosome, 10)


def test_population_contains_independent_lists(rng):
    population = initialize_population(5, 10, rng)

    assert len({id(chromosome) for chromosome in population}) == 10


@pytest.mark.parametrize("population_size", [0, -1, 2.5, True])
def test_invalid_population_size_is_rejected(population_size, rng):
    with pytest.raises(ValueError):
        initialize_population(5, population_size, rng)


def test_population_is_reproducible():
    rng_a = np.random.default_rng(42)
    rng_b = np.random.default_rng(42)

    assert initialize_population(10, 20, rng_a) == initialize_population(10, 20, rng_b)


# Single-point crossover


def test_crossover_produces_expected_children(rng):
    parent_a = [1, 3, 2, 1]
    parent_b = [4, 1, 1, 1]

    child_a, child_b = single_point_crossover(
        parent_a,
        parent_b,
        rng,
        cut_point=2,
    )

    assert child_a == [1, 3, 1, 1]
    assert child_b == [4, 1, 2, 1]


def test_crossover_does_not_modify_parents(rng):
    parent_a = [1, 3, 2, 1]
    parent_b = [4, 1, 1, 1]

    original_a = parent_a.copy()
    original_b = parent_b.copy()

    single_point_crossover(parent_a, parent_b, rng)

    assert parent_a == original_a
    assert parent_b == original_b


@pytest.mark.parametrize("city_count", [4, 5, 10, 25, 50])
def test_crossover_preserves_validity(city_count, rng):
    parent_a = random_chromosome(city_count, rng)
    parent_b = random_chromosome(city_count, rng)

    child_a, child_b = single_point_crossover(parent_a, parent_b, rng)

    validate_chromosome(child_a, city_count)
    validate_chromosome(child_b, city_count)


@pytest.mark.parametrize("cut_point", [0, -1, 4, 1.5, True])
def test_invalid_cut_point_is_rejected(cut_point, rng):
    with pytest.raises(ValueError):
        single_point_crossover(
            [1, 3, 2, 1],
            [4, 1, 1, 1],
            rng,
            cut_point=cut_point,
        )


def test_crossover_rejects_different_parent_lengths(rng):
    with pytest.raises(ValueError):
        single_point_crossover([1, 2, 1], [1, 1], rng)


def test_crossover_rejects_invalid_parent(rng):
    with pytest.raises(ValueError):
        single_point_crossover([4, 2, 1], [1, 1, 1], rng)


def test_two_city_crossover_returns_independent_copies(rng):
    parent_a = [1]
    parent_b = [1]

    child_a, child_b = single_point_crossover(parent_a, parent_b, rng)

    assert child_a == child_b == [1]
    assert child_a is not parent_a
    assert child_b is not parent_b


# Bounded mutation


def test_mutation_changes_exactly_one_gene(rng):
    original = [1, 2, 1]
    mutated = bounded_mutation(original, rng)

    changes = sum(before != after for before, after in zip(original, mutated, strict=True))

    assert changes == 1


def test_mutation_does_not_modify_original(rng):
    chromosome = [1, 2, 1]
    original = chromosome.copy()

    bounded_mutation(chromosome, rng)

    assert chromosome == original


def test_mutation_changes_requested_position(rng):
    chromosome = [1, 2, 1]

    mutated = bounded_mutation(
        chromosome,
        rng,
        position=1,
    )

    assert mutated == [1, 1, 1]


@pytest.mark.parametrize("city_count", [4, 5, 10, 25, 50])
def test_mutation_preserves_validity(city_count, rng):
    chromosome = random_chromosome(city_count, rng)

    mutated = bounded_mutation(chromosome, rng)

    validate_chromosome(mutated, city_count)

    assert mutated[-1] == 1


@pytest.mark.parametrize("position", [-1, 2, 3, 0.5, True])
def test_invalid_mutation_position_is_rejected(position, rng):
    with pytest.raises(ValueError):
        bounded_mutation(
            [1, 2, 1],
            rng,
            position=position,
        )


def test_mutation_rejects_invalid_chromosome(rng):
    with pytest.raises(ValueError):
        bounded_mutation([4, 2, 1], rng)


def test_two_city_mutation_is_no_op(rng):
    chromosome = [1]

    mutated = bounded_mutation(chromosome, rng)

    assert mutated == chromosome
    assert mutated is not chromosome


# Combined genetic operations


def test_repeated_genetic_operations_preserve_validity(rng):
    city_count = 25

    parent_a = random_chromosome(city_count, rng)
    parent_b = random_chromosome(city_count, rng)

    for _ in range(1000):
        child_a, child_b = single_point_crossover(
            parent_a,
            parent_b,
            rng,
        )

        parent_a = bounded_mutation(child_a, rng)
        parent_b = bounded_mutation(child_b, rng)

        validate_chromosome(parent_a, city_count)
        validate_chromosome(parent_b, city_count)
