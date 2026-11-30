"""Mathematical tests: exact counts, bounds and probability distributions."""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

from travorder.baselines import brute_force
from travorder.encoding import decode, encode, gene_upper_bounds
from travorder.engine import tournament_selection
from travorder.operators import initialize_population
from travorder.problem import TspInstance


def random_instance(city_count, seed):
    return TspInstance.random_euclidean(city_count, np.random.default_rng(seed))


def all_chromosomes(city_count):
    return itertools.product(*(range(1, bound + 1) for bound in range(city_count - 1, 0, -1)))


def minimum_spanning_tree_weight(distances):
    """Prim's algorithm on a complete graph."""
    count = len(distances)
    cheapest = {city: distances[0][city] for city in range(1, count)}
    total = 0.0

    while cheapest:
        city = min(cheapest, key=cheapest.get)
        total += cheapest.pop(city)
        for other in cheapest:
            cheapest[other] = min(cheapest[other], distances[city][other])

    return total


# The search space


@pytest.mark.parametrize("city_count", range(2, 8))
def test_the_search_space_holds_exactly_n_minus_one_factorial_chromosomes(city_count):
    bounds = gene_upper_bounds(city_count)

    assert math.prod(int(bound) for bound in bounds) == math.factorial(city_count - 1)
    assert sum(1 for _ in all_chromosomes(city_count)) == math.factorial(city_count - 1)


@pytest.mark.parametrize("city_count", range(2, 8))
def test_decoding_is_a_bijection_onto_every_route_from_the_start(city_count):
    instance = random_instance(city_count, 1)

    routes = [tuple(decode(instance, chromosome)) for chromosome in all_chromosomes(city_count)]
    every_route = {(0, *order) for order in itertools.permutations(range(1, city_count))}

    assert len(routes) == len(set(routes))
    for chromosome, route in zip(all_chromosomes(city_count), routes, strict=True):
        assert tuple(encode(instance, route)) == chromosome
    assert set(routes) == every_route


@pytest.mark.parametrize("city_count", range(3, 8))
def test_mirror_images_halve_the_number_of_distinct_tours(city_count):
    instance = random_instance(city_count, 2)
    tours = set()

    for chromosome in all_chromosomes(city_count):
        route = decode(instance, chromosome)
        mirror = [route[0], *reversed(route[1:])]

        assert instance.route_length(route) == pytest.approx(instance.route_length(mirror))
        tours.add(min(tuple(route), tuple(mirror)))

    assert len(tours) == math.factorial(city_count - 1) // 2


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("city_count", [4, 6, 7])
def test_the_encoding_can_represent_the_exact_optimum(city_count, seed):
    instance = random_instance(city_count, seed)

    best_over_all_chromosomes = min(
        instance.route_length(decode(instance, chromosome))
        for chromosome in all_chromosomes(city_count)
    )

    assert best_over_all_chromosomes == pytest.approx(brute_force(instance).best_cost)


# Bounds on the optimum


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("city_count", [5, 7, 8])
def test_the_optimum_respects_two_lower_bounds(city_count, seed):
    instance = random_instance(city_count, seed)
    optimum = brute_force(instance).best_cost
    distances = instance.distance_matrix.tolist()

    # Any tour must reach the farthest city and come back.
    assert optimum >= 2 * max(distances[0]) - 1e-9
    # Deleting one edge from a tour leaves a spanning tree, which cannot beat the cheapest one.
    assert optimum >= minimum_spanning_tree_weight(distances) - 1e-9


# Tournament selection


@pytest.mark.parametrize("population_size", [2, 5, 10, 30])
def test_every_tournament_has_exactly_one_winner(population_size):
    for size in range(1, population_size + 1):
        total = sum(
            math.comb(population_size - rank, size - 1) for rank in range(1, population_size + 1)
        )

        assert total == math.comb(population_size, size)


@pytest.mark.parametrize("tournament_size", [1, 2, 3, 5, 10])
def test_expected_winner_rank_is_n_plus_one_over_k_plus_one(tournament_size):
    population_size = 10

    expected = sum(
        Fraction(rank * math.comb(population_size - rank, tournament_size - 1))
        / math.comb(population_size, tournament_size)
        for rank in range(1, population_size + 1)
    )

    assert expected == Fraction(population_size + 1, tournament_size + 1)


@pytest.mark.parametrize("tournament_size", [1, 2, 3, 5])
def test_simulated_tournaments_follow_the_exact_rank_probabilities(tournament_size):
    population_size = 10
    draws = 10_000
    rng = np.random.default_rng(123)
    costs = np.arange(1, population_size + 1, dtype=float)  # a cost equals its rank

    wins = np.zeros(population_size)
    for _ in range(draws):
        wins[tournament_selection(costs, tournament_size, rng)] += 1

    for rank in range(1, population_size + 1):
        probability = math.comb(population_size - rank, tournament_size - 1) / math.comb(
            population_size, tournament_size
        )
        tolerance = 6 * math.sqrt(probability * (1 - probability) / draws)

        assert wins[rank - 1] / draws == pytest.approx(probability, abs=tolerance + 1e-12)


# Diversity of a random starting population


@pytest.mark.parametrize(("city_count", "population_size"), [(4, 6), (5, 30), (6, 100)])
def test_random_starting_diversity_matches_the_coupon_collector_expectation(
    city_count, population_size
):
    space = math.factorial(city_count - 1)
    expected = space * (1 - (1 - 1 / space) ** population_size)
    trials = 500

    counts = np.array(
        [
            len(
                {
                    tuple(chromosome)
                    for chromosome in initialize_population(
                        city_count, population_size, np.random.default_rng(seed)
                    )
                }
            )
            for seed in range(trials)
        ]
    )
    standard_error = counts.std(ddof=1) / math.sqrt(trials)

    assert counts.mean() == pytest.approx(expected, abs=6 * standard_error)
