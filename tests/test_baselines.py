"""Tests for the baseline algorithms."""

import itertools
import math

import numpy as np
import pytest

from travorder.baselines import (
    BaselineResult,
    brute_force,
    nearest_neighbour,
    random_search,
)
from travorder.encoding import decode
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


def random_instance(city_count, seed):
    return TspInstance.random_euclidean(
        city_count,
        np.random.default_rng(seed),
    )


# BaselineResult


def make_baseline(**changes):
    values = {
        "method": "random_search",
        "best_route": (0, 1, 2, 3),
        "best_cost": 18.4,
        "runtime_seconds": 0.1,
        "best_cost_history": (20.0, 19.0, 18.4),
    }

    values.update(changes)

    return BaselineResult(**values)


def test_evaluations_equal_the_history_length():
    assert make_baseline().evaluations == 3


def test_evaluations_to_best_counts_from_one():
    assert make_baseline().evaluations_to_best == 3

    result = make_baseline(best_cost_history=(18.4, 18.4, 18.4))

    assert result.evaluations_to_best == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"method": ""},
        {"method": "   "},
        {"method": 123},
        {"best_cost_history": ()},
        {"best_cost_history": (18.4, 19.0, 18.4)},
        {"best_cost_history": (20.0, float("nan"), 18.4)},
        {"best_cost_history": (20.0, float("inf"), 18.4)},
        {"best_cost_history": (20.0, 0.0)},
        {"best_cost_history": (-1.0, -2.0)},
        {"best_cost": 17.0},
        {"best_cost": float("nan")},
        {"runtime_seconds": -0.5},
        {"runtime_seconds": float("inf")},
        {"best_route": ()},
        {"best_route": (0,)},
        {"best_route": (1, 0, 2, 3)},
        {"best_route": (0, 1, 1, 3)},
        {"best_route": (0, 1, 2, 4)},
        {"best_route": (0, 1, 2, -1)},
        {"best_route": (0, True, 2, 3)},
        {"best_route": (0, 1.0, 2, 3)},
        {"best_route": (0, np.bool_(True), 2, 3)},
    ],
    ids=[
        "empty-method",
        "blank-method",
        "wrong-method-type",
        "empty-history",
        "history-increases",
        "nan-in-history",
        "infinity-in-history",
        "zero-history-cost",
        "negative-history-cost",
        "cost-mismatch",
        "nan-best-cost",
        "negative-time",
        "infinite-time",
        "empty-route",
        "single-city-route",
        "wrong-start",
        "repeated-city",
        "missing-city",
        "negative-city",
        "boolean-city",
        "float-city",
        "numpy-boolean-city",
    ],
)
def test_invalid_baseline_results_are_rejected(changes):
    with pytest.raises(ValueError):
        make_baseline(**changes)


# Nearest neighbour


def test_nearest_neighbour_on_the_example(example_instance):
    result = nearest_neighbour(example_instance)

    assert result.best_route == (0, 1, 2, 3)
    assert result.best_cost == pytest.approx(18.4)


def test_nearest_neighbour_uses_one_evaluation():
    instance = random_instance(15, 1)

    result = nearest_neighbour(instance)

    assert result.evaluations == 1
    assert result.evaluations_to_best == 1


def test_nearest_neighbour_visits_every_city_once():
    instance = random_instance(20, 2)

    result = nearest_neighbour(instance)

    instance.validate_route(result.best_route)

    assert result.best_route[0] == 0


@pytest.mark.parametrize("seed", range(10))
def test_nearest_neighbour_is_the_all_ones_chromosome(seed):
    instance = random_instance(12, seed)

    result = nearest_neighbour(instance)

    chromosome = [1] * (instance.city_count - 1)

    assert list(result.best_route) == decode(instance, chromosome)


def test_nearest_neighbour_is_not_always_optimal():
    edges = {
        ("A", "B"): 1.0,
        ("A", "C"): 2.0,
        ("A", "D"): 20.0,
        ("B", "C"): 3.0,
        ("B", "D"): 4.0,
        ("C", "D"): 5.0,
    }

    instance = TspInstance.from_edges(edges)

    greedy = nearest_neighbour(instance)
    exact = brute_force(instance)

    assert greedy.best_cost == pytest.approx(29.0)
    assert exact.best_cost == pytest.approx(12.0)

    assert exact.best_cost < greedy.best_cost


# Random search


def test_random_search_uses_exactly_the_budget():
    instance = random_instance(10, 1)

    result = random_search(
        instance,
        250,
        np.random.default_rng(0),
    )

    assert result.evaluations == 250


def test_random_search_cost_matches_its_route():
    instance = random_instance(10, 1)

    result = random_search(
        instance,
        100,
        np.random.default_rng(0),
    )

    instance.validate_route(result.best_route)

    assert result.best_route[0] == 0

    assert instance.route_length(result.best_route) == pytest.approx(result.best_cost)


def test_random_search_is_reproducible():
    instance = random_instance(15, 3)

    first = random_search(
        instance,
        200,
        np.random.default_rng(5),
    )

    second = random_search(
        instance,
        200,
        np.random.default_rng(5),
    )

    assert first.best_route == second.best_route
    assert first.best_cost_history == second.best_cost_history


def test_random_search_with_one_evaluation():
    instance = random_instance(10, 1)

    result = random_search(
        instance,
        1,
        np.random.default_rng(0),
    )

    assert result.evaluations == 1
    assert result.evaluations_to_best == 1
    assert result.best_cost == result.best_cost_history[0]


def test_a_larger_budget_is_never_worse_with_the_same_seed():
    instance = random_instance(20, 4)

    short = random_search(
        instance,
        50,
        np.random.default_rng(7),
    )

    long = random_search(
        instance,
        500,
        np.random.default_rng(7),
    )

    assert long.best_cost <= short.best_cost
    assert long.best_cost_history[:50] == short.best_cost_history


def test_random_search_history_never_increases():
    instance = random_instance(25, 4)

    result = random_search(
        instance,
        500,
        np.random.default_rng(0),
    )

    assert (np.diff(result.best_cost_history) <= 0).all()

    assert result.best_cost <= result.best_cost_history[0]


@pytest.mark.parametrize(
    "budget",
    [0, -1, 2.5, True, np.bool_(True), "10"],
)
def test_invalid_random_search_budgets_are_rejected(budget):
    instance = random_instance(5, 0)

    with pytest.raises(ValueError):
        random_search(
            instance,
            budget,
            np.random.default_rng(0),
        )


def test_random_search_counts_repeated_routes():
    instance = random_instance(2, 0)

    result = random_search(
        instance,
        20,
        np.random.default_rng(0),
    )

    assert result.evaluations == 20
    assert result.best_route == (0, 1)

    assert len(set(result.best_cost_history)) == 1


# Brute force


def test_brute_force_finds_the_shortest_example_route(
    example_instance,
):
    result = brute_force(example_instance)

    assert result.best_cost == pytest.approx(18.4)
    assert result.evaluations == 3


@pytest.mark.parametrize("city_count", [2, 3, 4, 5, 6, 7, 8])
def test_brute_force_checks_half_of_all_routes(city_count):
    result = brute_force(random_instance(city_count, 0))

    expected = max(
        1,
        math.factorial(city_count - 1) // 2,
    )

    assert result.evaluations == expected


@pytest.mark.parametrize("seed", range(5))
def test_skipping_reversed_routes_does_not_change_the_optimum(seed):
    instance = random_instance(7, seed)

    every_route = min(
        instance.route_length((0, *order)) for order in itertools.permutations(range(1, 7))
    )

    assert brute_force(instance).best_cost == pytest.approx(every_route)


def test_brute_force_refuses_large_instances():
    with pytest.raises(ValueError, match="limited"):
        brute_force(random_instance(11, 0))


@pytest.mark.parametrize("max_cities", [1, 2.5, True])
def test_invalid_city_limits_are_rejected(max_cities):
    with pytest.raises(ValueError):
        brute_force(
            random_instance(5, 0),
            max_cities=max_cities,
        )


def test_brute_force_accepts_instance_at_the_city_limit():
    result = brute_force(
        random_instance(5, 0),
        max_cities=5,
    )

    assert result.evaluations == 12


# Shared baseline invariants


@pytest.mark.parametrize(
    "algorithm",
    [
        nearest_neighbour,
        brute_force,
        lambda instance: random_search(
            instance,
            100,
            np.random.default_rng(0),
        ),
    ],
    ids=["nearest-neighbour", "brute-force", "random-search"],
)
def test_baseline_result_is_consistent(algorithm, example_instance):
    result = algorithm(example_instance)

    example_instance.validate_route(result.best_route)

    assert result.best_route[0] == 0

    assert result.best_cost == pytest.approx(example_instance.route_length(result.best_route))

    assert result.runtime_seconds >= 0
    assert result.evaluations >= 1

    assert 1 <= result.evaluations_to_best <= result.evaluations

    assert (np.diff(result.best_cost_history) <= 0).all()


# Comparing baselines


@pytest.mark.parametrize("seed", range(10))
def test_no_heuristic_beats_the_exact_optimum(seed):
    instance = random_instance(8, seed)

    optimum = brute_force(instance).best_cost

    greedy = nearest_neighbour(instance).best_cost

    sampled = random_search(
        instance,
        500,
        np.random.default_rng(seed),
    ).best_cost

    assert greedy >= optimum or math.isclose(
        greedy,
        optimum,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    assert sampled >= optimum or math.isclose(
        sampled,
        optimum,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
