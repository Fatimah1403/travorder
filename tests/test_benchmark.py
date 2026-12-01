"""Tests for instance sets and parameter tuning."""

import numpy as np
import pytest

from travorder.baselines import nearest_neighbour
from travorder.benchmark import (
    MAX_INSTANCES_PER_SET,
    REPORTING_FIRST_SEED,
    TUNING_FIRST_SEED,
    generate_instances,
    relative_cost,
    reporting_instances,
    settings_grid,
    tune,
    tuning_instances,
)
from travorder.permutation_ga import permutation_ga
from travorder.problem import TspInstance
from travorder.solver import GAConfig, run_ga


class FakeResult:
    def __init__(self, best_cost):
        self.best_cost = best_cost


# Instance sets


def test_instance_sets_are_reproducible():
    first = generate_instances(8, 3, 100)
    second = generate_instances(8, 3, 100)

    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a.distance_matrix, b.distance_matrix)


def test_consecutive_seeds_give_different_instances():
    first, second = generate_instances(8, 2, 100)

    assert not np.array_equal(first.distance_matrix, second.distance_matrix)


def test_a_longer_set_extends_a_shorter_one():
    short = generate_instances(8, 2, 100)
    long = generate_instances(8, 4, 100)

    for a, b in zip(short, long, strict=False):
        np.testing.assert_array_equal(a.distance_matrix, b.distance_matrix)


def test_tuning_and_reporting_sets_share_no_instance():
    tuning = tuning_instances(8, 5)
    reporting = reporting_instances(8, 5)

    for a in tuning:
        for b in reporting:
            assert not np.array_equal(a.distance_matrix, b.distance_matrix)


def test_seed_ranges_are_disjoint():
    assert TUNING_FIRST_SEED + MAX_INSTANCES_PER_SET <= REPORTING_FIRST_SEED


def test_default_set_sizes():
    assert len(tuning_instances(6)) == 5
    assert len(reporting_instances(6)) == 10


@pytest.mark.parametrize(
    ("city_count", "count", "first_seed"),
    [
        (1, 3, 0),
        (2.5, 3, 0),
        (8, 0, 0),
        (8, True, 0),
        (8, 3, -1),
        (8, MAX_INSTANCES_PER_SET + 1, 0),
    ],
)
def test_invalid_instance_requests_are_rejected(city_count, count, first_seed):
    with pytest.raises(ValueError):
        generate_instances(city_count, count, first_seed)


# Relative cost


def test_relative_cost_is_a_ratio():
    assert relative_cost(9.0, 10.0) == pytest.approx(0.9)
    assert relative_cost(10.0, 10.0) == 1.0


@pytest.mark.parametrize(
    ("cost", "reference"),
    [(0.0, 1.0), (1.0, 0.0), (-1.0, 1.0), (float("nan"), 1.0), (1.0, float("inf"))],
)
def test_invalid_relative_costs_are_rejected(cost, reference):
    with pytest.raises(ValueError):
        relative_cost(cost, reference)


# The settings grid


def test_grid_expands_to_every_combination():
    grid = settings_grid({"mutation_rate": [0.1, 0.5], "tournament_size": [2, 3, 5]})

    assert len(grid) == 6
    assert {"mutation_rate": 0.5, "tournament_size": 3} in grid


def test_grid_order_is_stable():
    grid = settings_grid({"a": [1, 2], "b": [10, 20]})

    assert grid == [
        {"a": 1, "b": 10},
        {"a": 1, "b": 20},
        {"a": 2, "b": 10},
        {"a": 2, "b": 20},
    ]


@pytest.mark.parametrize("grid", [{}, {"mutation_rate": []}])
def test_empty_grids_are_rejected(grid):
    with pytest.raises(ValueError):
        settings_grid(grid)


# Tuning


def test_tuning_ranks_settings_best_first():
    instances = generate_instances(6, 3, 0)

    def fake_algorithm(instance, config):
        # A lower mutation rate is always better here.
        return FakeResult(nearest_neighbour(instance).best_cost * (1 + config.mutation_rate))

    records = tune(
        fake_algorithm,
        instances,
        GAConfig(population_size=10, max_evaluations=50),
        {"mutation_rate": [0.5, 0.1, 0.9]},
        seeds=[0, 1],
    )

    assert [record.settings["mutation_rate"] for record in records] == [0.1, 0.5, 0.9]
    assert records[0].mean_relative_cost == pytest.approx(1.1)
    assert records[0].runs == 6


def test_every_run_receives_the_requested_setting_and_seed():
    seen = set()

    def recording_algorithm(instance, config):
        seen.add((config.mutation_rate, config.seed))
        return FakeResult(10.0)

    tune(
        recording_algorithm,
        generate_instances(5, 2, 0),
        GAConfig(population_size=10, max_evaluations=50),
        {"mutation_rate": [0.1, 0.9]},
        seeds=[3, 4],
    )

    assert seen == {(0.1, 3), (0.1, 4), (0.9, 3), (0.9, 4)}


def test_standard_error_comes_from_the_spread_between_instances():
    instances = generate_instances(6, 4, 0)
    factors = [0.8, 1.0, 0.9, 1.1]
    results = iter(factors)

    def varying_factor(instance, config):
        return FakeResult(nearest_neighbour(instance).best_cost * next(results))

    records = tune(
        varying_factor,
        instances,
        GAConfig(population_size=10, max_evaluations=50),
        {"mutation_rate": [0.2]},
        seeds=[0],
    )

    assert records[0].mean_relative_cost == pytest.approx(np.mean(factors))
    assert records[0].standard_error == pytest.approx(np.std(factors, ddof=1) / 2)


def test_equal_scores_on_every_instance_give_no_standard_error():
    records = tune(
        lambda instance, config: FakeResult(nearest_neighbour(instance).best_cost),
        generate_instances(6, 3, 0),
        GAConfig(population_size=10, max_evaluations=50),
        {"mutation_rate": [0.2]},
        seeds=[0],
    )

    assert records[0].standard_error == 0.0


def test_tuning_does_not_change_the_base_config():
    base = GAConfig(population_size=10, max_evaluations=50, mutation_rate=0.2, seed=0)

    tune(
        lambda instance, config: FakeResult(10.0),
        generate_instances(5, 1, 0),
        base,
        {"mutation_rate": [0.9]},
        seeds=[5],
    )

    assert base.mutation_rate == 0.2
    assert base.seed == 0


@pytest.mark.parametrize("seeds", [[], ()])
def test_tuning_needs_seeds(seeds):
    with pytest.raises(ValueError):
        tune(
            lambda instance, config: FakeResult(10.0),
            generate_instances(5, 1, 0),
            GAConfig(population_size=10, max_evaluations=50),
            {"mutation_rate": [0.2]},
            seeds=seeds,
        )


def test_tuning_needs_instances():
    with pytest.raises(ValueError):
        tune(
            lambda instance, config: FakeResult(10.0),
            [],
            GAConfig(population_size=10, max_evaluations=50),
            {"mutation_rate": [0.2]},
            seeds=[0],
        )


@pytest.mark.parametrize("algorithm", [run_ga, permutation_ga], ids=["travorder", "permutation"])
def test_both_genetic_algorithms_can_be_tuned(algorithm):
    records = tune(
        algorithm,
        generate_instances(8, 2, 0),
        GAConfig(population_size=10, max_evaluations=100),
        {"mutation_rate": [0.2, 1.0]},
        seeds=[0, 1],
    )

    assert len(records) == 2
    assert records[0].mean_relative_cost <= records[1].mean_relative_cost
    assert all(record.mean_relative_cost > 0 for record in records)


def test_tuning_is_reproducible():
    def run():
        return tune(
            run_ga,
            generate_instances(8, 2, 0),
            GAConfig(population_size=10, max_evaluations=100),
            {"mutation_rate": [0.2, 1.0]},
            seeds=[0, 1],
        )

    assert run() == run()


def test_instances_are_valid_problems():
    for instance in tuning_instances(10, 3):
        assert isinstance(instance, TspInstance)
        assert instance.has_unique_distances()