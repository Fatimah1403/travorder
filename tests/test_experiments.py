"""Tests for controlled experimental execution."""

import json
from dataclasses import replace

import numpy as np
import pytest
from travorder.benchmark import generate_instances

from travorder.experiments import (
    effective_budget,
    first_evaluation_at_target,
    run_instance_experiment,
    run_reporting_experiments,
    save_results,
)
from travorder.solver import GAConfig


@pytest.fixture
def instance():
    return generate_instances(5, 1, 100)[0]


@pytest.fixture
def config():
    return GAConfig(
        population_size=6,
        max_evaluations=30,
        tournament_size=2,
        elite_count=1,
        stagnation_limit=None,
    )


@pytest.fixture
def records(instance, config):
    return run_instance_experiment(
        instance,
        instance_seed=100,
        seeds=[0, 1],
        travorder_config=config,
        permutation_config=config,
    )


def test_effective_budget(config):
    assert effective_budget(config) == 26


def test_default_effective_budget():
    assert effective_budget(GAConfig()) == 9998


def test_target_can_be_reached_on_first_evaluation():
    assert first_evaluation_at_target([5, 4, 3], 5) == 1


def test_first_target_crossing():
    assert (
        first_evaluation_at_target(
            [10, 8, 8, 6],
            8,
        )
        == 2
    )


def test_unreached_target_returns_none():
    assert (
        first_evaluation_at_target(
            [10, 8, 6],
            5,
        )
        is None
    )


@pytest.mark.parametrize("target", [0, -1, np.nan, np.inf])
def test_invalid_targets_are_rejected(target):
    with pytest.raises(ValueError):
        first_evaluation_at_target([10, 8], target)


def test_increasing_history_is_rejected():
    with pytest.raises(ValueError):
        first_evaluation_at_target([5, 6, 4], 4)


def test_all_five_algorithms_are_present(records):
    assert {row.algorithm for row in records} == {
        "travorder",
        "permutation_ga",
        "random_search",
        "nearest_neighbour",
        "brute_force",
    }


def test_deterministic_algorithms_run_once(records):
    for algorithm in ("brute_force", "nearest_neighbour"):
        matching = [row for row in records if row.algorithm == algorithm]

        assert len(matching) == 1
        assert matching[0].run_seed is None


def test_stochastic_algorithms_run_for_every_seed(records):
    for algorithm in (
        "travorder",
        "permutation_ga",
        "random_search",
    ):
        matching = [row for row in records if row.algorithm == algorithm]

        assert len(matching) == 2
        assert {row.run_seed for row in matching} == {0, 1}


def test_stochastic_algorithms_have_equal_budgets(
    records,
    config,
):
    for row in records:
        if row.run_seed is not None:
            assert row.evaluations == effective_budget(config)


def test_histories_match_reported_evaluations(records):
    for row in records:
        assert len(row.best_cost_history) == row.evaluations
        assert row.best_cost_history[-1] == row.best_cost

        assert np.all(np.diff(row.best_cost_history) <= 0)


def test_evaluations_to_best_are_exact(records):
    for row in records:
        assert row.evaluations_to_best == (row.best_cost_history.index(row.best_cost) + 1)


def test_known_optimum_is_shared(records):
    optimums = {row.optimum_cost for row in records}

    assert len(optimums) == 1
    assert None not in optimums


def test_exact_reference_has_zero_gap(records):
    exact = next(row for row in records if row.algorithm == "brute_force")

    assert exact.optimality_gap_percent == 0


def test_nearest_neighbour_has_unit_relative_cost(records):
    nearest = next(row for row in records if row.algorithm == "nearest_neighbour")

    assert nearest.relative_cost == 1.0


def test_all_routes_are_valid(instance, records):
    for row in records:
        instance.validate_route(row.best_route)

        assert row.best_cost == pytest.approx(instance.route_length(row.best_route))


def test_missing_diversity_is_not_reported_as_zero(records):
    for row in records:
        if row.algorithm == "travorder":
            assert row.diversity_history is not None
            assert 0 < row.final_diversity <= 1
        else:
            assert row.diversity_history is None
            assert row.final_diversity is None


def test_unknown_optimum_is_not_invented(instance, config):
    records = run_instance_experiment(
        instance,
        100,
        [0],
        config,
        config,
        exact_max_cities=4,
    )

    assert all(row.algorithm != "brute_force" for row in records)

    assert all(row.optimum_cost is None and row.optimality_gap_percent is None for row in records)


def test_unequal_budgets_are_rejected(instance, config):
    other = replace(
        config,
        max_evaluations=50,
    )

    with pytest.raises(ValueError, match="equal"):
        run_instance_experiment(
            instance,
            100,
            [0],
            config,
            other,
        )


def test_stagnation_is_disabled(instance, config):
    other = replace(
        config,
        stagnation_limit=2,
    )

    with pytest.raises(ValueError, match="stagnation"):
        run_instance_experiment(
            instance,
            100,
            [0],
            other,
            config,
        )


@pytest.mark.parametrize("seeds", [[], [0, 0], [-1], [True]])
def test_invalid_seeds_are_rejected(
    instance,
    config,
    seeds,
):
    with pytest.raises(ValueError):
        run_instance_experiment(
            instance,
            100,
            seeds,
            config,
            config,
        )


def test_reporting_uses_distinct_instance_seeds(config):
    records = run_reporting_experiments(
        5,
        2,
        [0],
        config,
        config,
    )

    assert {row.instance_seed for row in records} == {20000, 20001}


def test_experiments_are_reproducible(instance, config):
    def execute():
        return run_instance_experiment(
            instance,
            100,
            [0, 1],
            config,
            config,
        )

    first = [replace(row, runtime_seconds=0) for row in execute()]

    second = [replace(row, runtime_seconds=0) for row in execute()]

    assert first == second


def test_results_are_saved(records, tmp_path):
    save_results(records, tmp_path)

    json_file = tmp_path / "raw_results.json"
    csv_file = tmp_path / "run_summary.csv"

    assert json_file.exists()
    assert csv_file.exists()

    data = json.loads(json_file.read_text(encoding="utf-8"))

    assert len(data) == len(records)
    assert "best_cost_history" in data[0]


def test_empty_results_cannot_be_saved(tmp_path):
    with pytest.raises(ValueError):
        save_results([], tmp_path)
