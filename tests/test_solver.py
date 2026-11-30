"""Tests for genetic algorithm settings and results."""

import dataclasses
import math

import numpy as np
import pytest

from travorder.solver import GAConfig, GAResult, GenerationStats, has_improved


def describe(settings):
    return ", ".join(f"{name}={value!r}" for name, value in settings.items())


def test_default_settings_are_valid():
    config = GAConfig()

    assert config.population_size == 100
    assert config.stagnation_limit is None


def test_offspring_per_generation_excludes_elites():
    config = GAConfig(population_size=10, max_evaluations=100, elite_count=2)

    assert config.offspring_per_generation == 8


def test_max_generations_follows_the_budget_formula():
    config = GAConfig(population_size=10, max_evaluations=100, elite_count=2)

    generations = config.max_generations

    # Evaluations = population + generations * offspring
    assert generations == 11
    assert 10 + generations * 8 <= 100
    assert 10 + (generations + 1) * 8 > 100


def test_budget_equal_to_population_allows_no_generations():
    config = GAConfig(population_size=10, max_evaluations=10)

    assert config.max_generations == 0


def test_smallest_valid_population_is_accepted():
    config = GAConfig(population_size=2, max_evaluations=2, tournament_size=2, elite_count=1)

    assert config.offspring_per_generation == 1


def test_settings_cannot_be_changed_after_creation():
    config = GAConfig()

    with pytest.raises(dataclasses.FrozenInstanceError):
        config.seed = 5


@pytest.mark.parametrize(
    "settings",
    [
        {"population_size": 1},
        {"population_size": 2.5},
        {"population_size": True},
        {"population_size": 10, "max_evaluations": 9},
        {"max_evaluations": 0},
        {"tournament_size": 0},
        {"tournament_size": 101},
        {"elite_count": -1},
        {"elite_count": 100},
        {"crossover_rate": 1.5},
        {"crossover_rate": float("nan")},
        {"mutation_rate": -0.1},
        {"mutation_rate": "0.2"},
        {"mutation_rate": True},
        {"stagnation_limit": 0},
        {"stagnation_limit": 2.5},
        {"seed": -1},
        {"seed": 1.5},
    ],
    ids=describe,
)
def test_invalid_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        GAConfig(**settings)


def make_stats(**changes):
    values = {
        "generation": 0,
        "evaluations": 6,
        "best_cost": 18.4,
        "mean_cost": 21.3,
        "worst_cost": 25.6,
        "best_so_far_cost": 18.4,
        "unique_chromosomes": 4,
    }
    values.update(changes)
    return GenerationStats(**values)


def test_valid_generation_stats_are_accepted():
    stats = make_stats()

    assert stats.best_cost == pytest.approx(18.4)
    assert stats.unique_chromosomes == 4


def test_generation_stats_cannot_be_changed():
    with pytest.raises(dataclasses.FrozenInstanceError):
        make_stats().best_cost = 1.0


@pytest.mark.parametrize(
    "changes",
    [
        {"generation": -1},
        {"generation": True},
        {"evaluations": 0},
        {"unique_chromosomes": 0},
        {"best_cost": float("nan")},
        {"mean_cost": float("inf")},
        {"best_cost": 30.0},
        {"best_so_far_cost": 19.0},
    ],
    ids=describe,
)
def test_invalid_generation_stats_are_rejected(changes):
    with pytest.raises(ValueError):
        make_stats(**changes)


# GAResult


def make_history(best_costs=(20.0, 19.0, 19.0, 18.4)):
    rows = []
    best_so_far = math.inf
    for generation, best in enumerate(best_costs):
        best_so_far = min(best_so_far, best)
        rows.append(
            GenerationStats(
                generation=generation,
                evaluations=10 + 8 * generation,
                best_cost=best,
                mean_cost=best + 2.0,
                worst_cost=best + 4.0,
                best_so_far_cost=best_so_far,
                unique_chromosomes=5,
            )
        )
    return tuple(rows)


def make_result(**changes):
    values = {
        "best_chromosome": (1, 1, 1),
        "best_route": (0, 1, 2, 3),
        "best_cost": 18.4,
        "runtime_seconds": 0.01,
        "stopped_because": "budget",
        "history": make_history(),
        "config": GAConfig(population_size=10, max_evaluations=100, elite_count=2),
    }
    values.update(changes)
    return GAResult(**values)


def test_generations_and_evaluations_come_from_the_history():
    result = make_result()

    assert result.generations == 3
    assert result.evaluations == 10 + 3 * 8


def test_best_cost_history_never_increases():
    result = make_result()

    np.testing.assert_allclose(result.best_cost_history, [20.0, 19.0, 19.0, 18.4])
    assert (np.diff(result.best_cost_history) <= 0).all()


def test_histories_have_one_entry_per_generation_plus_the_start():
    result = make_result()

    assert len(result.mean_cost_history) == result.generations + 1
    assert len(result.unique_chromosome_history) == result.generations + 1


def test_evaluations_to_best_when_found_late():
    assert make_result().evaluations_to_best == 10 + 3 * 8


def test_evaluations_to_best_when_found_in_the_start_population():
    result = make_result(history=make_history((18.4, 18.4, 18.4)))

    assert result.evaluations_to_best == 10


def test_result_cannot_be_changed():
    with pytest.raises(dataclasses.FrozenInstanceError):
        make_result().best_cost = 1.0


@pytest.mark.parametrize(
    "changes",
    [
        {"history": ()},
        {"history": ("not stats",)},
        {"history": make_history()[::-1]},
        {"stopped_because": "timeout"},
        {"runtime_seconds": -1.0},
        {"runtime_seconds": float("nan")},
        {"best_route": (0, 1, 2)},
        {"best_cost": 19.9},
        {"config": "not a config"},
    ],
    ids=[
        "empty-history",
        "wrong-item",
        "wrong-order",
        "bad-stop",
        "negative-time",
        "nan-time",
        "length-mismatch",
        "cost-mismatch",
        "bad-config",
    ],
)
def test_invalid_results_are_rejected(changes):
    with pytest.raises(ValueError):
        make_result(**changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"mean_cost": 10.0},
        {"mean_cost": 30.0},
        {
            "best_cost": -1.0,
            "best_so_far_cost": -1.0,
        },
    ],
    ids=[
        "mean-below-best",
        "mean-above-worst",
        "negative-cost",
    ],
)
def test_inconsistent_generation_costs_are_rejected(changes):
    with pytest.raises(ValueError):
        make_stats(**changes)


def test_initial_evaluation_count_must_match_population():
    history = list(make_history())

    history[0] = dataclasses.replace(history[0], evaluations=9)

    with pytest.raises(ValueError, match="Initial evaluations"):
        make_result(history=tuple(history))


def test_evaluation_budget_cannot_be_exceeded():
    history = list(make_history())

    history[-1] = dataclasses.replace(history[-1], evaluations=101)

    with pytest.raises(ValueError, match="budget"):
        make_result(history=tuple(history))


def test_unique_chromosomes_cannot_exceed_population():
    history = list(make_history())

    history[0] = dataclasses.replace(history[0], unique_chromosomes=11)

    with pytest.raises(ValueError, match="Unique chromosomes"):
        make_result(history=tuple(history))


def test_evaluation_counts_must_increase():
    history = list(make_history())

    history[1] = dataclasses.replace(history[1], evaluations=10)

    with pytest.raises(ValueError, match="strictly increase"):
        make_result(history=tuple(history))


def test_best_so_far_history_must_be_consistent():
    history = list(make_history())

    history[2] = dataclasses.replace(history[2], best_so_far_cost=18.0)

    with pytest.raises(ValueError, match="inconsistent"):
        make_result(history=tuple(history))


def test_elitism_prevents_worsening_generation_best():
    history = make_history((18.4, 19.0, 19.0))

    with pytest.raises(ValueError, match="elitism"):
        make_result(history=history)


def test_best_so_far_is_preserved_without_elitism():
    config = GAConfig(
        population_size=10,
        max_evaluations=100,
        elite_count=0,
    )

    history = tuple(
        dataclasses.replace(row, evaluations=10 + 10 * row.generation)
        for row in make_history((18.4, 19.0, 19.0))
    )

    result = make_result(
        config=config,
        history=history,
    )

    np.testing.assert_allclose(
        result.best_cost_history,
        [18.4, 18.4, 18.4],
    )

    assert result.evaluations_to_best == 10


@pytest.mark.parametrize(
    "mean",
    [
        float(np.full(6, 18.4).mean()),
        float(np.nextafter(18.4, np.inf)),
        float(np.nextafter(18.4, -np.inf)),
        18.4,
    ],
    ids=[
        "computed-mean",
        "rounded-above",
        "rounded-below",
        "exact-mean",
    ],
)
def test_mean_of_identical_costs_is_accepted_despite_rounding(mean):
    stats = make_stats(
        best_cost=18.4,
        mean_cost=mean,
        worst_cost=18.4,
    )

    assert stats.best_cost == 18.4
    assert stats.mean_cost == mean
    assert stats.worst_cost == 18.4


def test_floating_point_noise_is_not_an_improvement():
    assert not has_improved(18.4, 18.4 - 2e-15)


def test_a_real_reduction_is_an_improvement():
    assert has_improved(18.4, 18.3)
