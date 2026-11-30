"""Tests for distance-ranked chromosome encoding."""

import math
from itertools import permutations, product

import numpy as np
import pytest

from travorder.encoding import (
    decode,
    encode,
    gene_upper_bounds,
    validate_chromosome,
)
from travorder.problem import TspInstance

EXAMPLE_EDGES = {
    ("B", "L"): 3.0,
    ("L", "M"): 4.5,
    ("M", "S"): 3.1,
    ("S", "L"): 5.7,
    ("B", "M"): 7.6,
    ("B", "S"): 7.8,
}


@pytest.fixture
def example_instance():
    return TspInstance.from_edges(EXAMPLE_EDGES)


# Gene bounds


def test_bounds_for_four_cities():
    assert gene_upper_bounds(4).tolist() == [3, 2, 1]


def test_bounds_for_five_cities():
    assert gene_upper_bounds(5).tolist() == [4, 3, 2, 1]


def test_two_cities_have_a_single_gene_fixed_at_one():
    assert gene_upper_bounds(2).tolist() == [1]


@pytest.mark.parametrize("city_count", [0, 1, -1, 4.5, True, "4"])
def test_invalid_city_counts_are_rejected(city_count):
    with pytest.raises(ValueError):
        gene_upper_bounds(city_count)


@pytest.mark.parametrize("city_count", [3, 4, 5, 6, 7])
def test_number_of_chromosomes_equals_number_of_routes(city_count):
    chromosome_count = math.prod(gene_upper_bounds(city_count).tolist())

    assert chromosome_count == math.factorial(city_count - 1)


# Chromosome validation


@pytest.mark.parametrize(
    "chromosome",
    [
        [1, 1, 1],
        [3, 2, 1],
        [2, 1, 1],
        [3, 1, 1],
        np.array([1, 2, 1], dtype=np.int64),
    ],
)
def test_valid_chromosomes_are_accepted(chromosome):
    validate_chromosome(chromosome, city_count=4)


@pytest.mark.parametrize(
    "chromosome",
    [
        [1, 1],
        [1, 1, 1, 1],
        [0, 1, 1],
        [4, 1, 1],
        [1, 3, 1],
        [1, 1, 2],
        [1.0, 1, 1],
        [True, 1, 1],
        [np.bool_(True), 1, 1],
        [-1, 1, 1],
        ["1", 1, 1],
    ],
    ids=[
        "too_short",
        "too_long",
        "zero_gene",
        "first_gene_too_large",
        "second_gene_too_large",
        "last_gene_not_one",
        "float_gene",
        "boolean_gene",
        "numpy_boolean_gene",
        "negative_gene",
        "string_gene",
    ],
)
def test_invalid_chromosomes_are_rejected(chromosome):
    with pytest.raises(ValueError):
        validate_chromosome(chromosome, city_count=4)


# Known decoding and encoding results


@pytest.mark.parametrize(
    ("chromosome", "expected_route", "expected_length"),
    [
        ([1, 1, 1], [0, 1, 2, 3], 18.4),
        ([1, 2, 1], [0, 1, 3, 2], 19.4),
        ([2, 1, 1], [0, 2, 3, 1], 19.4),
        ([2, 2, 1], [0, 2, 1, 3], 25.6),
        ([3, 1, 1], [0, 3, 2, 1], 18.4),
        ([3, 2, 1], [0, 3, 1, 2], 25.6),
    ],
)
def test_known_chromosomes(
    example_instance,
    chromosome,
    expected_route,
    expected_length,
):
    route = decode(example_instance, chromosome)

    assert route == expected_route
    assert example_instance.route_length(route) == pytest.approx(expected_length)
    assert encode(example_instance, route) == chromosome


# Exhaustive one-to-one verification


def test_all_chromosomes_map_to_all_fixed_start_routes(example_instance):
    bounds = gene_upper_bounds(example_instance.city_count)

    chromosomes = list(product(*(range(1, int(bound) + 1) for bound in bounds)))

    decoded_routes = {tuple(decode(example_instance, chromosome)) for chromosome in chromosomes}

    expected_routes = {(0, *remaining) for remaining in permutations([1, 2, 3])}

    assert len(decoded_routes) == len(chromosomes)
    assert decoded_routes == expected_routes


def test_encoding_decoding_round_trip(example_instance):
    for remaining in permutations([1, 2, 3]):
        original_route = [0, *remaining]

        chromosome = encode(example_instance, original_route)
        restored_route = decode(example_instance, chromosome)

        assert restored_route == original_route


def test_alternative_starting_city(example_instance):
    chromosome = [1, 2, 1]

    route = decode(example_instance, chromosome, start_city=2)

    assert route[0] == 2
    assert sorted(route) == [0, 1, 2, 3]

    assert encode(example_instance, route, start_city=2) == chromosome


# Invalid inputs


@pytest.mark.parametrize("start_city", [-1, 4, True, 1.5])
def test_invalid_starting_city_is_rejected(example_instance, start_city):
    with pytest.raises(ValueError):
        decode(
            example_instance,
            [1, 1, 1],
            start_city=start_city,
        )


def test_decode_rejects_invalid_chromosome(example_instance):
    with pytest.raises(ValueError):
        decode(example_instance, [4, 1, 1])


def test_encode_rejects_repeated_city(example_instance):
    with pytest.raises(ValueError):
        encode(example_instance, [0, 1, 1, 3])


def test_encode_rejects_incorrect_start(example_instance):
    with pytest.raises(ValueError):
        encode(example_instance, [1, 0, 2, 3])


def test_equal_distances_are_rejected():
    instance = TspInstance.from_edges(
        {
            ("A", "B"): 1.0,
            ("B", "C"): 1.0,
            ("A", "C"): 2.0,
        }
    )

    with pytest.raises(ValueError, match="unique distances"):
        decode(instance, [1, 1])

    with pytest.raises(ValueError, match="unique distances"):
        encode(instance, [0, 1, 2])
