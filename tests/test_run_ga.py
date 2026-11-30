"""Integration tests for the complete TravOrder genetic algorithm."""

from dataclasses import replace

import numpy as np
import pytest

from travorder.baselines import brute_force
from travorder.permutation_ga import permutation_ga
from travorder.problem import TspInstance
from travorder.solver import (
    GAConfig,
    GAResult,
    has_improved,
    run_ga,
)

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


@pytest.fixture
def example_result(example_instance):
    return run_ga(
        example_instance,
        GAConfig(
            population_size=10,
            max_evaluations=100,
            elite_count=2,
            seed=42,
        ),
    )


# ------------------------------------------------------------
# Result structure
# ------------------------------------------------------------


def test_run_ga_returns_a_result(example_instance):
    result = run_ga(
        example_instance,
        GAConfig(
            population_size=10,
            max_evaluations=100,
        ),
    )

    assert isinstance(result, GAResult)
    assert result.stopped_because == "budget"


def test_generation_zero_is_the_evaluated_starting_population():
    config = GAConfig(
        population_size=20,
        max_evaluations=200,
    )

    result = run_ga(random_instance(10, 1), config)

    first = result.history[0]

    assert first.generation == 0
    assert first.evaluations == config.population_size
    assert first.best_so_far_cost == first.best_cost


def test_best_route_and_cost_are_consistent():
    instance = random_instance(12, 2)

    result = run_ga(
        instance,
        GAConfig(
            population_size=20,
            max_evaluations=400,
            seed=3,
        ),
    )

    assert result.best_route[0] == 0
    assert sorted(result.best_route) == list(range(12))

    assert instance.route_length(result.best_route) == pytest.approx(result.best_cost)


def test_best_chromosome_has_one_gene_fewer_than_cities():
    result = run_ga(
        random_instance(9, 3),
        GAConfig(
            population_size=10,
            max_evaluations=100,
        ),
    )

    assert len(result.best_chromosome) == 8


def test_result_preserves_configuration(example_result):
    assert example_result.config.population_size == 10
    assert example_result.config.seed == 42
    assert example_result.config.max_evaluations == 100


def test_runtime_is_finite_and_nonnegative(example_result):
    assert np.isfinite(example_result.runtime_seconds)
    assert example_result.runtime_seconds >= 0


# ------------------------------------------------------------
# Evaluation budget
# ------------------------------------------------------------


@pytest.mark.parametrize("elite_count", [0, 1, 2, 3])
def test_evaluations_follow_the_budget_formula(elite_count):
    config = GAConfig(
        population_size=10,
        max_evaluations=100,
        elite_count=elite_count,
    )

    result = run_ga(
        random_instance(10, 4),
        config,
    )

    expected = config.population_size + config.max_generations * config.offspring_per_generation

    assert result.evaluations == expected
    assert result.evaluations <= config.max_evaluations
    assert result.generations == config.max_generations


def test_budget_equal_to_population_evaluates_only_generation_zero():
    config = GAConfig(
        population_size=10,
        max_evaluations=10,
    )

    result = run_ga(
        random_instance(8, 5),
        config,
    )

    assert result.generations == 0
    assert len(result.history) == 1
    assert result.evaluations == 10
    assert result.stopped_because == "budget"


def test_elites_are_not_re_evaluated(
    monkeypatch,
    example_instance,
):
    calls = 0
    original = TspInstance.route_length

    def counted(self, route):
        nonlocal calls

        calls += 1
        return original(self, route)

    monkeypatch.setattr(
        TspInstance,
        "route_length",
        counted,
    )

    result = run_ga(
        example_instance,
        GAConfig(
            population_size=10,
            max_evaluations=100,
            elite_count=2,
        ),
    )

    assert calls == result.evaluations == 98


def test_each_generation_evaluates_only_offspring(example_result):
    differences = np.diff(example_result.evaluation_history)

    assert np.all(differences == example_result.config.offspring_per_generation)


def test_permutation_ga_and_travorder_use_same_budget(
    example_instance,
):
    config = GAConfig(
        population_size=10,
        max_evaluations=100,
        elite_count=2,
        seed=5,
    )

    proposed = run_ga(example_instance, config)
    baseline = permutation_ga(example_instance, config)

    assert proposed.evaluations == baseline.evaluations


# ------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------


def test_same_seed_gives_same_run():
    instance = random_instance(12, 6)

    config = GAConfig(
        population_size=20,
        max_evaluations=400,
        seed=9,
    )

    first = run_ga(instance, config)
    second = run_ga(instance, config)

    assert first.history == second.history

    assert first.best_chromosome == second.best_chromosome
    assert first.best_route == second.best_route

    assert first.evaluation_best_cost_history == second.evaluation_best_cost_history


def test_different_seeds_explore_differently():
    instance = random_instance(12, 6)

    first = run_ga(
        instance,
        GAConfig(
            population_size=20,
            max_evaluations=400,
            seed=1,
        ),
    )

    second = run_ga(
        instance,
        GAConfig(
            population_size=20,
            max_evaluations=400,
            seed=2,
        ),
    )

    assert first.history != second.history


def test_larger_budget_extends_the_same_run():
    instance = random_instance(15, 7)

    short = run_ga(
        instance,
        GAConfig(
            population_size=20,
            max_evaluations=100,
            seed=4,
        ),
    )

    long = run_ga(
        instance,
        GAConfig(
            population_size=20,
            max_evaluations=500,
            seed=4,
        ),
    )

    assert long.history[: len(short.history)] == short.history

    assert (
        long.evaluation_best_cost_history[: short.evaluations] == short.evaluation_best_cost_history
    )

    assert long.best_cost <= short.best_cost


# ------------------------------------------------------------
# Generation history
# ------------------------------------------------------------


@pytest.mark.parametrize("seed", range(10))
def test_history_invariants_hold_across_seeds(seed):
    instance = random_instance(12, seed)

    result = run_ga(
        instance,
        GAConfig(
            population_size=20,
            max_evaluations=600,
            seed=seed,
        ),
    )

    assert np.all(np.diff(result.best_cost_history) <= 0)

    assert result.best_cost_history[-1] == result.best_cost


def test_elitism_prevents_generation_best_from_getting_worse():
    result = run_ga(
        random_instance(15, 8),
        GAConfig(
            population_size=30,
            max_evaluations=900,
            elite_count=2,
            mutation_rate=1.0,
        ),
    )

    generation_bests = [row.best_cost for row in result.history]

    assert generation_bests == sorted(
        generation_bests,
        reverse=True,
    )


def test_best_so_far_survives_without_elitism():
    result = run_ga(
        random_instance(15, 8),
        GAConfig(
            population_size=30,
            max_evaluations=900,
            elite_count=0,
            mutation_rate=1.0,
        ),
    )

    assert np.all(np.diff(result.best_cost_history) <= 0)


def test_mean_cost_improves_in_seeded_example():
    result = run_ga(
        random_instance(20, 9),
        GAConfig(
            population_size=50,
            max_evaluations=5_000,
            seed=1,
        ),
    )

    assert result.mean_cost_history[-1] < result.mean_cost_history[0]


def test_worst_cost_history_matches_generation_records(
    example_result,
):
    expected = [row.worst_cost for row in example_result.history]

    np.testing.assert_array_equal(
        example_result.worst_cost_history,
        expected,
    )


# ------------------------------------------------------------
# Population diversity
# ------------------------------------------------------------


def test_unique_chromosomes_stay_within_population():
    config = GAConfig(
        population_size=20,
        max_evaluations=400,
    )

    result = run_ga(
        random_instance(12, 10),
        config,
    )

    assert np.all(result.unique_chromosome_history >= 1)

    assert np.all(result.unique_chromosome_history <= config.population_size)


def test_normalized_diversity_matches_unique_count(
    example_result,
):
    expected = example_result.unique_chromosome_history / example_result.config.population_size

    np.testing.assert_array_equal(
        example_result.diversity_history,
        expected,
    )


def test_normalized_diversity_stays_within_valid_bounds(
    example_result,
):
    minimum = 1 / example_result.config.population_size

    assert np.all(example_result.diversity_history >= minimum)

    assert np.all(example_result.diversity_history <= 1.0)


def test_diversity_never_grows_without_crossover_or_mutation():
    config = GAConfig(
        population_size=30,
        max_evaluations=600,
        crossover_rate=0.0,
        mutation_rate=0.0,
    )

    result = run_ga(
        random_instance(12, 11),
        config,
    )

    assert np.all(np.diff(result.unique_chromosome_history) <= 0)


def test_selection_alone_collapses_diversity():
    config = GAConfig(
        population_size=30,
        max_evaluations=3_000,
        tournament_size=5,
        crossover_rate=0.0,
        mutation_rate=0.0,
    )

    result = run_ga(
        random_instance(12, 11),
        config,
    )

    assert result.unique_chromosome_history[-1] < result.unique_chromosome_history[0]


# ------------------------------------------------------------
# Stopping rules
# ------------------------------------------------------------


def stagnating_instance():
    # Two cities permit only one distance-ranked chromosome.
    return random_instance(2, 1)


def test_stagnation_stops_run_early():
    config = GAConfig(
        population_size=10,
        max_evaluations=1_000,
        elite_count=2,
        stagnation_limit=3,
    )

    result = run_ga(
        stagnating_instance(),
        config,
    )

    assert result.stopped_because == "stagnation"
    assert result.generations == 3
    assert result.evaluations == 10 + 3 * 8


def test_without_stagnation_limit_run_uses_affordable_budget():
    config = GAConfig(
        population_size=10,
        max_evaluations=100,
        elite_count=2,
    )

    result = run_ga(
        stagnating_instance(),
        config,
    )

    assert result.stopped_because == "budget"
    assert result.generations == config.max_generations


def test_stagnation_on_final_generation_is_reported_as_budget():
    config = GAConfig(
        population_size=10,
        max_evaluations=34,
        elite_count=2,
        stagnation_limit=3,
    )

    result = run_ga(
        stagnating_instance(),
        config,
    )

    assert config.max_generations == 3
    assert result.stopped_because == "budget"


def test_budget_exhausted_before_stagnation_limit():
    config = GAConfig(
        population_size=50,
        max_evaluations=1_000,
        stagnation_limit=50,
        seed=1,
    )

    result = run_ga(
        random_instance(25, 12),
        config,
    )

    assert result.stopped_because == "budget"


def test_floating_point_noise_is_not_an_improvement():
    assert not has_improved(
        18.4,
        18.4 - 2e-15,
    )


def test_meaningful_reduction_is_an_improvement():
    assert has_improved(18.4, 18.3)


def test_equal_or_higher_cost_is_not_an_improvement():
    assert not has_improved(18.4, 18.4)
    assert not has_improved(18.4, 19.0)


# ------------------------------------------------------------
# Evaluation-level convergence
# ------------------------------------------------------------


def test_evaluation_history_matches_evaluation_count(
    example_result,
):
    assert len(example_result.evaluation_best_cost_history) == example_result.evaluations


def test_evaluation_best_cost_never_increases(example_result):
    history = np.asarray(example_result.evaluation_best_cost_history)

    assert np.all(np.diff(history) <= 0)
    assert history[-1] == example_result.best_cost


def test_evaluation_and_generation_histories_agree(
    example_result,
):
    history = np.asarray(example_result.evaluation_best_cost_history)

    np.testing.assert_array_equal(
        history[example_result.evaluation_history - 1],
        example_result.best_cost_history,
    )


def test_evaluations_to_best_matches_first_minimum(
    example_result,
):
    history = np.asarray(example_result.evaluation_best_cost_history)

    expected = int(np.argmin(history)) + 1

    assert example_result.evaluations_to_best == expected


def test_evaluation_history_matches_actual_fitness_calls(
    monkeypatch,
    example_instance,
):
    observed_costs = []

    original = TspInstance.route_length

    def recorded(self, route):
        cost = original(self, route)

        observed_costs.append(cost)

        return cost

    monkeypatch.setattr(
        TspInstance,
        "route_length",
        recorded,
    )

    result = run_ga(
        example_instance,
        GAConfig(
            population_size=10,
            max_evaluations=100,
            seed=3,
        ),
    )

    expected = np.minimum.accumulate(observed_costs)

    np.testing.assert_array_equal(
        result.evaluation_best_cost_history,
        expected,
    )

    assert result.evaluations_to_best == int(np.argmin(observed_costs)) + 1


def test_two_city_optimum_is_found_at_first_evaluation():
    result = run_ga(
        stagnating_instance(),
        GAConfig(
            population_size=10,
            max_evaluations=100,
        ),
    )

    assert result.evaluations_to_best == 1

    assert all(cost == result.best_cost for cost in result.evaluation_best_cost_history)


# ------------------------------------------------------------
# Result validation
# ------------------------------------------------------------


def test_result_rejects_truncated_evaluation_history(
    example_result,
):
    with pytest.raises(
        ValueError,
        match="one cost per evaluation",
    ):
        replace(
            example_result,
            evaluation_best_cost_history=(example_result.evaluation_best_cost_history[:-1]),
        )


@pytest.mark.parametrize("invalid_cost", [np.nan, np.inf, -np.inf])
def test_result_rejects_nonfinite_evaluation_cost(
    example_result,
    invalid_cost,
):
    history = list(example_result.evaluation_best_cost_history)

    history[0] = invalid_cost

    with pytest.raises(
        ValueError,
        match="finite costs",
    ):
        replace(
            example_result,
            evaluation_best_cost_history=tuple(history),
        )


def test_result_rejects_nonpositive_evaluation_cost(
    example_result,
):
    history = list(example_result.evaluation_best_cost_history)

    history[0] = 0.0

    with pytest.raises(
        ValueError,
        match="must be positive",
    ):
        replace(
            example_result,
            evaluation_best_cost_history=tuple(history),
        )


def test_result_rejects_increasing_evaluation_history(
    example_result,
):
    history = list(example_result.evaluation_best_cost_history)

    history[1] = history[0] + 1.0

    with pytest.raises(
        ValueError,
        match="cannot increase",
    ):
        replace(
            example_result,
            evaluation_best_cost_history=tuple(history),
        )


def test_result_rejects_incorrect_final_evaluation_cost(
    example_result,
):
    history = list(example_result.evaluation_best_cost_history)

    history[-1] = example_result.best_cost / 2

    with pytest.raises(
        ValueError,
        match="Final evaluation cost",
    ):
        replace(
            example_result,
            evaluation_best_cost_history=tuple(history),
        )


def test_result_rejects_inconsistent_generation_evaluation_count(
    example_result,
):
    history = list(example_result.history)

    history[1] = replace(
        history[1],
        evaluations=history[1].evaluations - 1,
    )

    with pytest.raises(
        ValueError,
        match="offspring_per_generation",
    ):
        replace(
            example_result,
            history=tuple(history),
        )


def test_result_rejects_inconsistent_generation_and_evaluation_history(
    example_result,
):
    history = list(example_result.evaluation_best_cost_history)

    initial_end = example_result.config.population_size

    higher_cost = max(history) + 1.0

    history[:initial_end] = [higher_cost] * initial_end

    with pytest.raises(
        ValueError,
        match="histories disagree|history disagree",
    ):
        replace(
            example_result,
            evaluation_best_cost_history=tuple(history),
        )


def test_legacy_result_retains_generation_end_estimate(
    example_result,
):
    legacy = replace(
        example_result,
        evaluation_best_cost_history=(),
    )

    expected = next(
        row.evaluations for row in legacy.history if row.best_so_far_cost == legacy.best_cost
    )

    assert legacy.evaluations_to_best == expected


# ------------------------------------------------------------
# Solution quality
# ------------------------------------------------------------


def test_run_ga_finds_shortest_example_route(example_instance):
    config = GAConfig(
        population_size=6,
        max_evaluations=60,
        tournament_size=2,
        elite_count=1,
        seed=2,
    )

    result = run_ga(
        example_instance,
        config,
    )

    assert result.best_cost == pytest.approx(18.4)


@pytest.mark.parametrize("seed", range(5))
def test_run_ga_never_beats_exact_optimum(seed):
    instance = random_instance(7, seed)

    result = run_ga(
        instance,
        GAConfig(
            population_size=20,
            max_evaluations=300,
            seed=seed,
        ),
    )

    exact = brute_force(instance)

    assert exact.best_cost <= result.best_cost + 1e-12


def test_run_ga_improves_starting_population_in_seeded_example():
    result = run_ga(
        random_instance(25, 13),
        GAConfig(
            population_size=50,
            max_evaluations=5_000,
            seed=5,
        ),
    )

    assert result.best_cost < result.history[0].best_cost


def test_two_city_instance_is_supported():
    result = run_ga(
        random_instance(2, 1),
        GAConfig(
            population_size=4,
            max_evaluations=20,
            tournament_size=2,
            elite_count=1,
        ),
    )

    assert result.best_route == (0, 1)
    assert result.best_chromosome == (1,)

    assert np.all(result.unique_chromosome_history == 1)


def test_invalid_config_is_rejected(example_instance):
    with pytest.raises(
        ValueError,
        match="Config must be a GAConfig",
    ):
        run_ga(example_instance, None)
