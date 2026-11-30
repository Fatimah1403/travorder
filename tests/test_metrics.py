"""Tests for measurements derived from run histories."""

import numpy as np
import pytest

from travorder.metrics import (
    best_cost_at_evaluation,
    generations_until_diversity_at_most,
    optimality_gap_percent,
)
from travorder.permutation_ga import permutation_ga
from travorder.problem import TspInstance
from travorder.solver import GAConfig, run_ga


def random_instance(city_count, seed):
    return TspInstance.random_euclidean(
        city_count,
        np.random.default_rng(seed),
    )


# --------------------------------------------------
# Diversity measurements
# --------------------------------------------------


def test_diversity_threshold_is_found_at_first_crossing():
    history = [1.0, 0.8, 0.5, 0.4, 0.3]

    assert generations_until_diversity_at_most(history, 0.5) == 2


def test_generation_zero_counts_when_it_already_qualifies():
    assert generations_until_diversity_at_most([0.4, 0.3], 0.5) == 0


def test_none_is_returned_when_threshold_is_never_reached():
    assert generations_until_diversity_at_most([1.0, 0.9, 0.8], 0.5) is None


def test_later_recovery_does_not_cancel_first_crossing():
    assert generations_until_diversity_at_most([1.0, 0.4, 0.9, 0.9], 0.5) == 1


def test_zero_threshold_is_never_reached():
    assert generations_until_diversity_at_most([1.0, 0.5, 0.1], 0.0) is None


def test_one_threshold_always_includes_generation_zero():
    assert generations_until_diversity_at_most([1.0, 0.5], 1.0) == 0


def test_diversity_accepts_numpy_arrays():
    history = np.array([1.0, 0.75, 0.5])

    assert generations_until_diversity_at_most(history, 0.5) == 2


@pytest.mark.parametrize(
    "history",
    [
        [],
        [0.0, 0.5],
        [-0.1, 0.5],
        [1.5],
        [float("nan")],
        [float("inf")],
        [[0.5]],
    ],
)
def test_invalid_diversity_histories_are_rejected(history):
    with pytest.raises(ValueError):
        generations_until_diversity_at_most(history, 0.5)


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, float("nan"), float("inf"), True],
)
def test_invalid_diversity_thresholds_are_rejected(threshold):
    with pytest.raises(ValueError):
        generations_until_diversity_at_most([1.0, 0.5], threshold)


def test_diversity_of_a_real_run_is_measurable():
    result = run_ga(
        random_instance(15, 1),
        GAConfig(
            population_size=50,
            max_evaluations=2_000,
            seed=2,
        ),
    )

    history = result.diversity_history

    expected = next(
        (generation for generation, diversity in enumerate(history) if diversity <= 0.5),
        None,
    )

    actual = generations_until_diversity_at_most(history, 0.5)

    assert actual == expected


# --------------------------------------------------
# Evaluation-level convergence
# --------------------------------------------------


def test_best_cost_is_read_at_requested_evaluation():
    history = [10.0, 10.0, 8.0, 8.0, 7.5]

    assert best_cost_at_evaluation(history, 1) == 10.0
    assert best_cost_at_evaluation(history, 3) == 8.0
    assert best_cost_at_evaluation(history, 5) == 7.5


def test_shorter_run_carries_forward_final_best():
    assert best_cost_at_evaluation([10.0, 8.0], 1_000) == 8.0


def test_constant_best_cost_history_is_valid():
    assert best_cost_at_evaluation([10.0, 10.0, 10.0], 3) == 10.0


def test_single_evaluation_history_is_valid():
    assert best_cost_at_evaluation([10.0], 1) == 10.0
    assert best_cost_at_evaluation([10.0], 100) == 10.0


def test_best_cost_accepts_numpy_arrays():
    history = np.array([10.0, 8.0, 7.0])

    assert best_cost_at_evaluation(history, 2) == 8.0


def test_increasing_best_cost_history_is_rejected():
    with pytest.raises(ValueError, match="non-increasing"):
        best_cost_at_evaluation([10.0, 8.0, 9.0], 3)


@pytest.mark.parametrize(
    "evaluation",
    [0, -1, 2.5, True],
)
def test_invalid_evaluation_counts_are_rejected(evaluation):
    with pytest.raises(ValueError):
        best_cost_at_evaluation([10.0, 8.0], evaluation)


@pytest.mark.parametrize(
    "history",
    [
        [],
        [10.0, float("nan")],
        [10.0, float("inf")],
        [0.0, 0.0],
        [-1.0],
        [[1.0, 2.0]],
    ],
)
def test_invalid_cost_histories_are_rejected(history):
    with pytest.raises(ValueError):
        best_cost_at_evaluation(history, 1)


def test_both_genetic_algorithms_can_use_same_checkpoint():
    instance = random_instance(15, 3)

    config = GAConfig(
        population_size=30,
        max_evaluations=900,
        seed=4,
    )

    travorder = run_ga(instance, config)
    baseline = permutation_ga(instance, config)

    proposed_history = travorder.evaluation_best_cost_history
    baseline_history = baseline.best_cost_history

    # Confirm both histories are recorded per fitness evaluation.
    assert len(proposed_history) == travorder.evaluations
    assert len(baseline_history) == baseline.evaluations

    checkpoint = 300

    assert travorder.evaluations >= checkpoint
    assert baseline.evaluations >= checkpoint

    travorder_cost = best_cost_at_evaluation(
        proposed_history,
        checkpoint,
    )

    baseline_cost = best_cost_at_evaluation(
        baseline_history,
        checkpoint,
    )

    assert travorder_cost == proposed_history[checkpoint - 1]
    assert baseline_cost == baseline_history[checkpoint - 1]

    assert travorder_cost >= travorder.best_cost
    assert baseline_cost >= baseline.best_cost


def test_last_evaluation_returns_final_best_cost():
    result = run_ga(
        random_instance(12, 5),
        GAConfig(
            population_size=20,
            max_evaluations=500,
            seed=6,
        ),
    )

    final = best_cost_at_evaluation(
        result.evaluation_best_cost_history,
        result.evaluations,
    )

    assert final == result.best_cost


# --------------------------------------------------
# Optimality gap
# --------------------------------------------------


def test_gap_is_percentage_of_optimum():
    assert optimality_gap_percent(110.0, 100.0) == pytest.approx(10.0)


def test_matching_optimum_gives_zero():
    assert optimality_gap_percent(18.4, 18.4) == 0.0


def test_floating_point_noise_gives_zero():
    assert optimality_gap_percent(18.4 - 2e-15, 18.4) == 0.0


def test_gap_matches_nearest_neighbour_example():
    assert optimality_gap_percent(4.062178, 3.119198) == pytest.approx(30.2315, abs=1e-3)


def test_cost_below_optimum_is_rejected():
    with pytest.raises(ValueError, match="below"):
        optimality_gap_percent(17.0, 18.4)


def test_non_finite_calculated_gap_is_rejected():
    with pytest.raises(ValueError):
        optimality_gap_percent(1e308, 1e-308)


@pytest.mark.parametrize(
    ("cost", "optimum"),
    [
        (0.0, 1.0),
        (1.0, 0.0),
        (-1.0, 1.0),
        (1.0, -1.0),
        (float("nan"), 1.0),
        (1.0, float("inf")),
        (True, 1.0),
        (1.0, True),
    ],
)
def test_invalid_gap_inputs_are_rejected(cost, optimum):
    with pytest.raises(ValueError):
        optimality_gap_percent(cost, optimum)
