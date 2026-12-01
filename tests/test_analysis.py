"""Tests for aggregate and paired experimental analysis."""

from dataclasses import replace

import numpy as np
import pytest

from travorder.analysis import (
    compare_genetic_algorithms,
    exact_sign_test,
    standard_error,
    summarize_results,
)
from travorder.experiments import (
    ExperimentRecord,
    run_reporting_experiments,
)
from travorder.solver import GAConfig


def make_record(
    algorithm,
    instance_seed,
    relative_cost,
    seed=0,
):
    cost = relative_cost * 10

    return ExperimentRecord(
        algorithm=algorithm,
        city_count=5,
        instance_seed=instance_seed,
        run_seed=seed,
        best_cost=cost,
        reference_cost=10.0,
        relative_cost=relative_cost,
        optimum_cost=None,
        optimality_gap_percent=None,
        evaluations=10,
        evaluations_to_best=1,
        evaluations_to_target=(1 if relative_cost <= 1 else None),
        target_cost=10.0,
        runtime_seconds=0.1,
        best_route=(0, 1, 2, 3, 4),
        best_cost_history=(cost,) * 10,
        diversity_history=None,
        final_diversity=None,
        generations_to_low_diversity=None,
        config=None,
    )


def test_standard_error():
    values = [1.0, 2.0, 3.0]

    assert standard_error(values) == pytest.approx(np.std(values, ddof=1) / np.sqrt(3))


def test_standard_error_with_identical_values():
    assert standard_error([2.0, 2.0, 2.0]) == 0


@pytest.mark.parametrize("values", [[], [1.0]])
def test_standard_error_requires_two_observations(values):
    with pytest.raises(ValueError):
        standard_error(values)


def test_sign_test_all_ties():
    assert exact_sign_test(0, 0) == 1.0


def test_sign_test_equal_wins_and_losses():
    assert exact_sign_test(5, 5) == 1.0


def test_sign_test_all_wins():
    assert exact_sign_test(5, 0) == pytest.approx(0.0625)


def test_sign_test_is_two_sided():
    assert exact_sign_test(8, 2) == exact_sign_test(2, 8)


def test_sign_test_rejects_negative_counts():
    with pytest.raises(ValueError):
        exact_sign_test(-1, 2)


def test_summary_averages_instances_not_raw_runs():
    records = [
        make_record("travorder", 100, 0.8, 0),
        make_record("travorder", 100, 0.8, 1),
        make_record("travorder", 100, 0.8, 2),
        make_record("travorder", 101, 1.0, 0),
    ]

    summary = summarize_results(records)[0]

    assert summary.instances == 2
    assert summary.runs == 4
    assert summary.mean_relative_cost == pytest.approx(0.9)


def test_unknown_metrics_remain_unavailable():
    records = [
        make_record("travorder", 100, 0.8),
        make_record("travorder", 101, 0.9),
    ]

    summary = summarize_results(records)[0]

    assert summary.mean_optimality_gap is None
    assert summary.optimal_success_rate is None
    assert summary.mean_final_diversity is None


def test_target_success_is_reported_separately():
    records = [
        make_record("travorder", 100, 0.8),
        make_record("travorder", 101, 1.2),
    ]

    summary = summarize_results(records)[0]

    assert summary.target_success_rate == 0.5
    assert summary.mean_evaluations_to_target == 1


def test_paired_comparison_counts_wins_ties_and_losses():
    records = [
        make_record("travorder", 100, 0.8),
        make_record("permutation_ga", 100, 0.9),
        make_record("travorder", 101, 0.9),
        make_record("permutation_ga", 101, 0.9),
        make_record("travorder", 102, 1.0),
        make_record("permutation_ga", 102, 0.8),
    ]

    comparison = compare_genetic_algorithms(records)[0]

    assert comparison.instances == 3
    assert comparison.wins == 1
    assert comparison.ties == 1
    assert comparison.losses == 1

    assert comparison.mean_difference == pytest.approx((-0.1 + 0 + 0.2) / 3)


def test_multiple_seeds_are_averaged_before_comparison():
    records = [
        make_record("travorder", 100, 0.8, 0),
        make_record("permutation_ga", 100, 0.9, 0),
        make_record("travorder", 100, 0.7, 1),
        make_record("permutation_ga", 100, 0.9, 1),
    ]

    comparison = compare_genetic_algorithms(records)[0]

    assert comparison.instances == 1
    assert comparison.wins == 1
    assert comparison.mean_difference == pytest.approx(-0.15)


def test_rounding_noise_is_treated_as_a_tie():
    records = [
        make_record("travorder", 100, 0.9),
        make_record(
            "permutation_ga",
            100,
            0.9 + 1e-12,
        ),
    ]

    comparison = compare_genetic_algorithms(records)[0]

    assert comparison.ties == 1


def test_missing_pair_is_rejected():
    records = [
        make_record("travorder", 100, 0.8),
    ]

    with pytest.raises(ValueError, match="missing"):
        compare_genetic_algorithms(records)


def test_duplicate_pair_is_rejected():
    record = make_record("travorder", 100, 0.8)

    with pytest.raises(ValueError, match="Duplicate"):
        compare_genetic_algorithms([record, record])


def test_unequal_pair_budgets_are_rejected():
    first = make_record("travorder", 100, 0.8)

    second = replace(
        make_record("permutation_ga", 100, 0.9),
        evaluations=20,
    )

    with pytest.raises(ValueError, match="budgets"):
        compare_genetic_algorithms([first, second])


def test_empty_analysis():
    assert summarize_results([]) == []
    assert compare_genetic_algorithms([]) == []


def test_analysis_integrates_with_real_experiments():
    config = GAConfig(
        population_size=6,
        max_evaluations=30,
        tournament_size=2,
        elite_count=1,
    )

    records = run_reporting_experiments(
        city_count=5,
        instance_count=2,
        seeds=[0, 1],
        travorder_config=config,
        permutation_config=config,
    )

    summaries = summarize_results(records)
    comparisons = compare_genetic_algorithms(records)

    assert len(summaries) == 5
    assert len(comparisons) == 1
    assert comparisons[0].instances == 2
