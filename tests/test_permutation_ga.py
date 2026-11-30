"""Tests for the permutation genetic algorithm baseline."""

import numpy as np
import pytest

from travorder.baselines import brute_force, random_search
from travorder.permutation_ga import (
    create_permutation_offspring,
    initialize_permutation_population,
    order_crossover,
    permutation_ga,
    swap_mutation,
)
from travorder.problem import TspInstance
from travorder.solver import GAConfig

PARENT_A = [1, 2, 3, 4, 5, 6, 7, 8]
PARENT_B = [3, 7, 5, 1, 6, 8, 2, 4]

EXAMPLE_EDGES = {
    ("B", "L"): 3.0,
    ("L", "M"): 4.5,
    ("M", "S"): 3.1,
    ("S", "L"): 5.7,
    ("B", "M"): 7.6,
    ("B", "S"): 7.8,
}


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def example_instance():
    return TspInstance.from_edges(EXAMPLE_EDGES)


def random_instance(city_count, seed):
    return TspInstance.random_euclidean(
        city_count,
        np.random.default_rng(seed),
    )


# Initial population


def test_initial_population_has_the_requested_shape(rng):
    population = initialize_permutation_population(9, 20, rng)

    assert len(population) == 20

    assert all(sorted(permutation) == list(range(1, 9)) for permutation in population)


def test_initial_population_is_reproducible():
    first = initialize_permutation_population(9, 20, np.random.default_rng(3))

    second = initialize_permutation_population(9, 20, np.random.default_rng(3))

    assert first == second


def test_two_city_population_contains_only_one_gene(rng):
    population = initialize_permutation_population(2, 10, rng)

    assert population == [[1]] * 10


def test_population_members_are_independent(rng):
    population = initialize_permutation_population(2, 10, rng)

    assert len({id(member) for member in population}) == 10


@pytest.mark.parametrize(
    "city_count",
    [0, 1, -1, 2.5, True],
)
def test_invalid_city_counts_are_rejected(city_count, rng):
    with pytest.raises(ValueError):
        initialize_permutation_population(city_count, 10, rng)


@pytest.mark.parametrize(
    "population_size",
    [0, -1, 2.5, True],
)
def test_invalid_population_sizes_are_rejected(population_size, rng):
    with pytest.raises(ValueError):
        initialize_permutation_population(5, population_size, rng)


# Order crossover


def test_order_crossover_matches_a_worked_example(rng):
    first, second = order_crossover(
        PARENT_A,
        PARENT_B,
        rng,
        cut_points=(3, 6),
    )

    assert first == [7, 1, 8, 4, 5, 6, 2, 3]
    assert second == [3, 4, 5, 1, 6, 8, 7, 2]


@pytest.mark.parametrize(
    "cut_points",
    [(0, 8), (0, 1), (7, 8), (2, 5), (1, 7)],
)
def test_children_keep_the_slice_of_their_slice_parent(
    rng,
    cut_points,
):
    start, stop = cut_points

    first, second = order_crossover(
        PARENT_A,
        PARENT_B,
        rng,
        cut_points=cut_points,
    )

    assert first[start:stop] == PARENT_A[start:stop]
    assert second[start:stop] == PARENT_B[start:stop]


def test_children_are_always_valid_permutations(rng):
    for _ in range(300):
        parent_a = (rng.permutation(10) + 1).tolist()
        parent_b = (rng.permutation(10) + 1).tolist()

        for child in order_crossover(parent_a, parent_b, rng):
            assert sorted(child) == list(range(1, 11))


def test_a_slice_covering_everything_copies_the_slice_parent(rng):
    first, second = order_crossover(
        PARENT_A,
        PARENT_B,
        rng,
        cut_points=(0, 8),
    )

    assert first == PARENT_A
    assert second == PARENT_B


def test_identical_parents_give_identical_children(rng):
    first, second = order_crossover(PARENT_A, PARENT_A, rng)

    assert first == PARENT_A
    assert second == PARENT_A


def test_order_crossover_does_not_change_its_parents(rng):
    parent_a = list(PARENT_A)
    parent_b = list(PARENT_B)

    order_crossover(parent_a, parent_b, rng)

    assert parent_a == PARENT_A
    assert parent_b == PARENT_B


def test_order_crossover_is_reproducible():
    first = order_crossover(
        PARENT_A,
        PARENT_B,
        np.random.default_rng(5),
    )

    second = order_crossover(
        PARENT_A,
        PARENT_B,
        np.random.default_rng(5),
    )

    assert first == second


def test_order_crossover_supports_a_single_gene(rng):
    first, second = order_crossover([1], [1], rng)

    assert first == [1]
    assert second == [1]
    assert first is not second


@pytest.mark.parametrize(
    ("parent_a", "parent_b"),
    [
        ([], []),
        ([1, 2, 2], [1, 2, 2]),
        ([1, 2, 3], [1, 2, 4]),
        ([1, 2, 3], [1, 2]),
        ([1, 2.5, 3], [1, 2.5, 3]),
        ([0, 1, 2], [0, 1, 2]),
        ([True, 2, 3], [True, 2, 3]),
    ],
    ids=[
        "empty",
        "repeated-city",
        "different-cities",
        "different-lengths",
        "float-city",
        "start-city-included",
        "boolean-city",
    ],
)
def test_invalid_parents_are_rejected(rng, parent_a, parent_b):
    with pytest.raises(ValueError):
        order_crossover(parent_a, parent_b, rng)


@pytest.mark.parametrize(
    "cut_points",
    [
        (3, 3),
        (5, 2),
        (-1, 2),
        (0, 9),
        (1.5, 3),
        (2, True),
        (1,),
        (1, 2, 3),
    ],
)
def test_invalid_cut_points_are_rejected(rng, cut_points):
    with pytest.raises(ValueError):
        order_crossover(
            PARENT_A,
            PARENT_B,
            rng,
            cut_points=cut_points,
        )


# Swap mutation


def test_swap_mutation_exchanges_the_chosen_positions(rng):
    assert swap_mutation(
        [1, 2, 3, 4, 5],
        rng,
        positions=(1, 3),
    ) == [1, 4, 3, 2, 5]


def test_swap_mutation_changes_exactly_two_positions(rng):
    for _ in range(100):
        mutated = swap_mutation(PARENT_A, rng)

        changed = sum(
            a != b
            for a, b in zip(
                PARENT_A,
                mutated,
                strict=True,
            )
        )

        assert changed == 2
        assert sorted(mutated) == PARENT_A


def test_swap_mutation_does_not_change_its_input(rng):
    original = list(PARENT_A)

    swap_mutation(original, rng)

    assert original == PARENT_A


def test_a_single_city_cannot_be_swapped(rng):
    original = [1]
    mutated = swap_mutation(original, rng)

    assert mutated == original
    assert mutated is not original


def test_explicit_invalid_positions_on_single_gene_are_rejected(rng):
    with pytest.raises(ValueError):
        swap_mutation([1], rng, positions=(0, 1))


def test_swap_mutation_is_reproducible():
    first = swap_mutation(
        PARENT_A,
        np.random.default_rng(8),
    )

    second = swap_mutation(
        PARENT_A,
        np.random.default_rng(8),
    )

    assert first == second


@pytest.mark.parametrize(
    "positions",
    [
        (2, 2),
        (-1, 3),
        (0, 8),
        (0.5, 2),
        (True, 2),
        (1,),
        (1, 2, 3),
    ],
)
def test_invalid_swap_positions_are_rejected(rng, positions):
    with pytest.raises(ValueError):
        swap_mutation(
            PARENT_A,
            rng,
            positions=positions,
        )


@pytest.mark.parametrize(
    "permutation",
    [[], [1, 1, 2], [0, 1, 2], [True, 2], [1.5, 2]],
)
def test_mutation_rejects_invalid_permutations(rng, permutation):
    with pytest.raises(ValueError):
        swap_mutation(permutation, rng)


# Offspring generation


@pytest.fixture
def offspring_population():
    return [
        list(PARENT_A),
        list(PARENT_B),
        list(reversed(PARENT_A)),
    ]


@pytest.fixture
def offspring_costs():
    return np.array([10.0, 20.0, 30.0])


@pytest.mark.parametrize("offspring_count", [0, 1, 2, 3, 7, 20])
def test_offspring_count_is_exact(
    offspring_population,
    offspring_costs,
    offspring_count,
    rng,
):
    offspring = create_permutation_offspring(
        offspring_population,
        offspring_costs,
        offspring_count,
        tournament_size=2,
        crossover_rate=0.9,
        mutation_rate=0.2,
        rng=rng,
    )

    assert len(offspring) == offspring_count


def test_all_offspring_are_valid_permutations(
    offspring_population,
    offspring_costs,
    rng,
):
    offspring = create_permutation_offspring(
        offspring_population,
        offspring_costs,
        offspring_count=100,
        tournament_size=2,
        crossover_rate=1.0,
        mutation_rate=1.0,
        rng=rng,
    )

    assert all(sorted(child) == PARENT_A for child in offspring)


def test_offspring_creation_does_not_modify_parents(
    offspring_population,
    offspring_costs,
    rng,
):
    original = [list(parent) for parent in offspring_population]

    create_permutation_offspring(
        offspring_population,
        offspring_costs,
        offspring_count=100,
        tournament_size=2,
        crossover_rate=1.0,
        mutation_rate=1.0,
        rng=rng,
    )

    assert offspring_population == original


def test_no_variation_copies_the_best_parent(
    offspring_population,
    offspring_costs,
    rng,
):
    children = create_permutation_offspring(
        offspring_population,
        offspring_costs,
        offspring_count=5,
        tournament_size=3,
        crossover_rate=0.0,
        mutation_rate=0.0,
        rng=rng,
    )

    assert children == [PARENT_A] * 5

    assert all(child is not offspring_population[0] for child in children)

    assert len({id(child) for child in children}) == 5


def test_offspring_generation_is_reproducible(
    offspring_population,
    offspring_costs,
):
    def generate(seed):
        return create_permutation_offspring(
            offspring_population,
            offspring_costs,
            offspring_count=20,
            tournament_size=2,
            crossover_rate=0.9,
            mutation_rate=0.2,
            rng=np.random.default_rng(seed),
        )

    assert generate(7) == generate(7)


@pytest.mark.parametrize(
    "changes",
    [
        {"offspring_count": -1},
        {"offspring_count": 2.5},
        {"offspring_count": True},
        {"tournament_size": 0},
        {"tournament_size": 4},
        {"crossover_rate": -0.1},
        {"crossover_rate": 1.1},
        {"mutation_rate": -0.1},
        {"mutation_rate": float("nan")},
    ],
)
def test_invalid_offspring_settings_are_rejected(
    offspring_population,
    offspring_costs,
    rng,
    changes,
):
    parameters = {
        "population": offspring_population,
        "costs": offspring_costs,
        "offspring_count": 10,
        "tournament_size": 2,
        "crossover_rate": 0.9,
        "mutation_rate": 0.2,
        "rng": rng,
    }

    parameters.update(changes)

    with pytest.raises(ValueError):
        create_permutation_offspring(**parameters)


@pytest.mark.parametrize(
    "costs",
    [
        np.array([]),
        np.array([1.0, 2.0]),
        np.array([[1.0, 2.0, 3.0]]),
        np.array([1.0, float("nan"), 3.0]),
        np.array([1.0, float("inf"), 3.0]),
    ],
)
def test_invalid_offspring_costs_are_rejected(
    offspring_population,
    costs,
    rng,
):
    with pytest.raises(ValueError):
        create_permutation_offspring(
            offspring_population,
            costs,
            offspring_count=10,
            tournament_size=2,
            crossover_rate=0.9,
            mutation_rate=0.2,
            rng=rng,
        )


def test_offspring_rejects_inconsistent_city_sets(rng):
    with pytest.raises(ValueError):
        create_permutation_offspring(
            [[1, 2, 3], [1, 2, 4]],
            np.array([10.0, 20.0]),
            offspring_count=5,
            tournament_size=2,
            crossover_rate=0.9,
            mutation_rate=0.2,
            rng=rng,
        )


def test_offspring_rejects_empty_population(rng):
    with pytest.raises(ValueError):
        create_permutation_offspring(
            [],
            np.array([]),
            offspring_count=5,
            tournament_size=1,
            crossover_rate=0.9,
            mutation_rate=0.2,
            rng=rng,
        )


# Full permutation genetic algorithm


def test_permutation_ga_solves_the_four_city_example(example_instance):
    config = GAConfig(
        population_size=20,
        max_evaluations=200,
        seed=42,
    )

    result = permutation_ga(example_instance, config)

    assert result.method == "permutation_ga"
    assert result.best_cost == pytest.approx(18.4)


def test_result_route_visits_every_city_once():
    instance = random_instance(15, 1)

    config = GAConfig(
        population_size=20,
        max_evaluations=200,
    )

    result = permutation_ga(instance, config)

    assert result.best_route[0] == 0
    assert sorted(result.best_route) == list(range(15))


def test_result_cost_matches_its_route():
    instance = random_instance(15, 2)

    config = GAConfig(
        population_size=20,
        max_evaluations=200,
    )

    result = permutation_ga(instance, config)

    assert instance.route_length(result.best_route) == pytest.approx(result.best_cost)


def test_permutation_ga_is_reproducible():
    instance = random_instance(15, 3)

    config = GAConfig(
        population_size=20,
        max_evaluations=300,
        seed=7,
    )

    first = permutation_ga(instance, config)
    second = permutation_ga(instance, config)

    assert first.best_route == second.best_route
    assert first.best_cost == second.best_cost
    assert first.best_cost_history == second.best_cost_history


@pytest.mark.parametrize("elite_count", [0, 1, 2, 3])
def test_evaluation_count_follows_budget_formula(
    example_instance,
    elite_count,
):
    config = GAConfig(
        population_size=10,
        max_evaluations=100,
        elite_count=elite_count,
    )

    result = permutation_ga(example_instance, config)

    expected_evaluations = (
        config.population_size + config.max_generations * config.offspring_per_generation
    )

    assert result.evaluations == expected_evaluations
    assert result.evaluations <= config.max_evaluations


def test_initial_population_only_when_budget_is_exhausted(
    example_instance,
):
    config = GAConfig(
        population_size=10,
        max_evaluations=10,
    )

    result = permutation_ga(example_instance, config)

    assert result.evaluations == 10


def test_insufficient_remaining_budget_prevents_extra_generation(
    example_instance,
):
    config = GAConfig(
        population_size=10,
        max_evaluations=17,
        elite_count=2,
    )

    result = permutation_ga(example_instance, config)

    assert config.max_generations == 0
    assert result.evaluations == 10


def test_best_cost_history_is_nonincreasing():
    instance = random_instance(15, 4)

    config = GAConfig(
        population_size=20,
        max_evaluations=300,
    )

    result = permutation_ga(instance, config)

    assert np.all(np.diff(result.best_cost_history) <= 0)

    assert result.best_cost_history[-1] == result.best_cost


def test_global_best_is_preserved_without_elitism():
    instance = random_instance(15, 4)

    config = GAConfig(
        population_size=20,
        max_evaluations=300,
        elite_count=0,
        mutation_rate=1.0,
    )

    result = permutation_ga(instance, config)

    assert np.all(np.diff(result.best_cost_history) <= 0)


def test_larger_budget_preserves_previous_search_history():
    instance = random_instance(20, 5)

    short = permutation_ga(
        instance,
        GAConfig(
            population_size=20,
            max_evaluations=100,
            seed=7,
        ),
    )

    long = permutation_ga(
        instance,
        GAConfig(
            population_size=20,
            max_evaluations=500,
            seed=7,
        ),
    )

    assert long.best_cost <= short.best_cost

    assert long.best_cost_history[: short.evaluations] == short.best_cost_history


def test_two_city_instance_is_supported():
    instance = random_instance(2, 1)

    config = GAConfig(
        population_size=10,
        max_evaluations=100,
        crossover_rate=1.0,
        mutation_rate=1.0,
    )

    result = permutation_ga(instance, config)

    assert result.best_route == (0, 1)
    assert result.best_cost == pytest.approx(instance.route_length([0, 1]))


def test_stagnation_stops_a_run_early():
    instance = random_instance(2, 1)

    config = GAConfig(
        population_size=10,
        max_evaluations=1000,
        elite_count=2,
        stagnation_limit=3,
    )

    result = permutation_ga(instance, config)

    assert result.evaluations == 10 + 3 * 8
    assert result.evaluations < config.max_evaluations


def test_permutation_ga_rejects_invalid_config(example_instance):
    with pytest.raises(ValueError):
        permutation_ga(example_instance, None)


@pytest.mark.parametrize("seed", range(5))
def test_permutation_ga_cannot_beat_exact_optimum(seed):
    instance = random_instance(7, seed)

    optimum = brute_force(instance).best_cost

    result = permutation_ga(
        instance,
        GAConfig(
            population_size=20,
            max_evaluations=300,
            seed=seed,
        ),
    )

    assert optimum <= result.best_cost + 1e-12


def test_random_search_can_use_the_same_actual_evaluation_budget():
    instance = random_instance(10, 5)

    config = GAConfig(
        population_size=20,
        max_evaluations=300,
        seed=7,
    )

    genetic_result = permutation_ga(instance, config)

    random_result = random_search(
        instance,
        genetic_result.evaluations,
        np.random.default_rng(7),
    )

    assert genetic_result.evaluations == random_result.evaluations


def test_elites_are_not_re_evaluated(monkeypatch, example_instance):
    calls = 0

    original_route_length = TspInstance.route_length

    def counted_route_length(self, route):
        nonlocal calls

        calls += 1

        return original_route_length(self, route)

    monkeypatch.setattr(
        TspInstance,
        "route_length",
        counted_route_length,
    )

    config = GAConfig(
        population_size=10,
        max_evaluations=100,
        elite_count=2,
    )

    result = permutation_ga(example_instance, config)

    assert calls == result.evaluations
    assert calls == 98
