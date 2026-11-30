"""Tests for the genetic algorithm components."""

import numpy as np
import pytest

from travorder.encoding import decode, validate_chromosome
from travorder.engine import (
    create_offspring,
    evaluate_population,
    select_elites,
    tournament_selection,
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


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def parent_population():
    return [
        [1, 1, 1],
        [1, 2, 1],
        [2, 1, 1],
        [2, 2, 1],
        [3, 1, 1],
        [3, 2, 1],
    ]


# Population evaluation


def test_population_costs_match_known_route_lengths(example_instance):
    population = [[1, 1, 1], [2, 2, 1], [3, 1, 1]]

    costs = evaluate_population(example_instance, population)

    assert costs == pytest.approx([18.4, 25.6, 18.4])


def test_evaluation_returns_one_cost_per_individual(example_instance):
    population = [[1, 1, 1]] * 7

    assert len(evaluate_population(example_instance, population)) == 7


def test_empty_population_is_rejected(example_instance):
    with pytest.raises(ValueError):
        evaluate_population(example_instance, [])


def test_invalid_chromosome_in_population_is_rejected(example_instance):
    with pytest.raises(ValueError):
        evaluate_population(example_instance, [[1, 1, 1], [4, 1, 1]])


# Tournament selection


def test_full_size_tournament_always_selects_the_best(rng):
    costs = np.array([9.0, 4.0, 7.0, 1.0, 8.0])

    for _ in range(50):
        assert tournament_selection(costs, tournament_size=5, rng=rng) == 3


def test_winner_is_the_cheapest_contestant(rng):
    costs = np.array([5.0, 3.0, 8.0, 6.0])

    winner = tournament_selection(costs, tournament_size=2, rng=rng)

    assert winner in {0, 1, 2, 3}
    assert winner != 2  # the worst individual can never win a tournament of two


def test_same_seed_selects_the_same_individual():
    costs = np.arange(100, dtype=float)

    first = tournament_selection(costs, 3, np.random.default_rng(7))
    second = tournament_selection(costs, 3, np.random.default_rng(7))

    assert first == second


def test_larger_tournaments_select_better_individuals(rng):
    costs = np.arange(100, dtype=float)

    def average_selected_cost(tournament_size):
        winners = [tournament_selection(costs, tournament_size, rng) for _ in range(2_000)]
        return costs[winners].mean()

    assert average_selected_cost(5) < average_selected_cost(2) < average_selected_cost(1)


def test_tournament_selects_cheapest_sampled_contestant():
    costs = np.array([5.0, 3.0, 8.0, 6.0])

    expected_rng = np.random.default_rng(42)
    actual_rng = np.random.default_rng(42)

    contestants = expected_rng.choice(
        len(costs),
        size=2,
        replace=False,
    )

    expected_winner = contestants[np.argmin(costs[contestants])]

    actual_winner = tournament_selection(
        costs,
        tournament_size=2,
        rng=actual_rng,
    )

    assert actual_winner == expected_winner


# Elitism


def test_elitism_selects_lowest_cost_individuals():
    population = [
        [2, 2, 1],
        [1, 2, 1],
        [1, 1, 1],
    ]

    costs = np.array([25.6, 19.4, 18.4])

    elites, elite_costs = select_elites(
        population,
        costs,
        elite_count=2,
    )

    assert elites == [[1, 1, 1], [1, 2, 1]]
    assert elite_costs == pytest.approx([18.4, 19.4])


def test_elites_are_independent_copies():
    population = [
        [1, 1, 1],
        [2, 2, 1],
    ]

    costs = np.array([18.4, 25.6])

    elites, elite_costs = select_elites(
        population,
        costs,
        elite_count=1,
    )

    elites[0][0] = 3
    elite_costs[0] = 100.0

    assert population[0] == [1, 1, 1]
    assert costs[0] == pytest.approx(18.4)


def test_zero_elites_is_supported():
    population = [[1, 1, 1], [2, 2, 1]]
    costs = np.array([18.4, 25.6])

    elites, elite_costs = select_elites(
        population,
        costs,
        elite_count=0,
    )

    assert elites == []
    assert elite_costs.size == 0


def test_elitism_preserves_order_when_costs_are_equal():
    population = [
        [1, 1, 1],
        [3, 1, 1],
        [2, 2, 1],
    ]

    costs = np.array([18.4, 18.4, 25.6])

    elites, _ = select_elites(
        population,
        costs,
        elite_count=1,
    )

    assert elites == [[1, 1, 1]]


@pytest.mark.parametrize(
    "elite_count",
    [-1, 3, 4, 1.5, True],
)
def test_invalid_elite_count_is_rejected(elite_count):
    population = [
        [1, 1, 1],
        [1, 2, 1],
        [2, 2, 1],
    ]

    costs = np.array([18.4, 19.4, 25.6])

    with pytest.raises(ValueError):
        select_elites(population, costs, elite_count)


def test_elitism_rejects_mismatched_costs():
    population = [
        [1, 1, 1],
        [2, 2, 1],
    ]

    with pytest.raises(ValueError):
        select_elites(
            population,
            np.array([18.4]),
            elite_count=1,
        )


def test_elitism_rejects_empty_population():
    with pytest.raises(ValueError):
        select_elites([], np.array([]), elite_count=0)


def test_elitism_rejects_nonfinite_costs():
    with pytest.raises(ValueError):
        select_elites(
            [[1, 1, 1], [2, 2, 1]],
            np.array([18.4, np.nan]),
            elite_count=1,
        )


@pytest.mark.parametrize("tournament_size", [0, -1, 6, 2.5, True])
def test_invalid_tournament_size_is_rejected(tournament_size, rng):
    with pytest.raises(ValueError):
        tournament_selection(np.arange(5, dtype=float), tournament_size, rng)


@pytest.mark.parametrize(
    "costs",
    [
        [],
        [[1.0, 2.0]],
        [1.0, np.nan, 3.0],
        [1.0, np.inf, 3.0],
        [1.0, -np.inf, 3.0],
    ],
    ids=[
        "empty",
        "two_dimensional",
        "nan",
        "positive_infinity",
        "negative_infinity",
    ],
)
def test_invalid_cost_arrays_are_rejected(costs, rng):
    with pytest.raises(ValueError):
        tournament_selection(
            np.asarray(costs),
            tournament_size=1,
            rng=rng,
        )


# Offspring generation


@pytest.mark.parametrize("offspring_count", [0, 1, 2, 5, 6, 25])
def test_offspring_count_is_exact(
    example_instance,
    parent_population,
    offspring_count,
    rng,
):
    costs = evaluate_population(example_instance, parent_population)

    offspring = create_offspring(
        parent_population,
        costs,
        offspring_count=offspring_count,
        tournament_size=3,
        crossover_rate=0.8,
        mutation_rate=0.2,
        rng=rng,
    )

    assert len(offspring) == offspring_count


def test_all_offspring_are_valid(
    example_instance,
    parent_population,
    rng,
):
    costs = evaluate_population(example_instance, parent_population)

    offspring = create_offspring(
        parent_population,
        costs,
        offspring_count=1000,
        tournament_size=3,
        crossover_rate=1.0,
        mutation_rate=1.0,
        rng=rng,
    )

    for chromosome in offspring:
        validate_chromosome(
            chromosome,
            example_instance.city_count,
        )

        route = decode(example_instance, chromosome)

        assert len(route) == example_instance.city_count
        assert set(route) == set(range(example_instance.city_count))


def test_offspring_do_not_modify_parent_population(
    example_instance,
    parent_population,
    rng,
):
    original_population = [chromosome.copy() for chromosome in parent_population]

    costs = evaluate_population(example_instance, parent_population)
    original_costs = costs.copy()

    offspring = create_offspring(
        parent_population,
        costs,
        offspring_count=100,
        tournament_size=3,
        crossover_rate=1.0,
        mutation_rate=1.0,
        rng=rng,
    )

    offspring[0][0] = 99

    assert parent_population == original_population
    np.testing.assert_array_equal(costs, original_costs)


def test_offspring_are_independent_of_each_other(rng):
    population = [[1, 1, 1]]
    costs = np.array([18.4])

    offspring = create_offspring(
        population,
        costs,
        offspring_count=3,
        tournament_size=1,
        crossover_rate=0.0,
        mutation_rate=0.0,
        rng=rng,
    )

    offspring[0][0] = 3

    assert offspring[1] == [1, 1, 1]
    assert offspring[2] == [1, 1, 1]
    assert population[0] == [1, 1, 1]


def test_zero_variation_only_copies_parents(
    example_instance,
    parent_population,
    rng,
):
    costs = evaluate_population(example_instance, parent_population)

    offspring = create_offspring(
        parent_population,
        costs,
        offspring_count=100,
        tournament_size=3,
        crossover_rate=0.0,
        mutation_rate=0.0,
        rng=rng,
    )

    assert all(child in parent_population for child in offspring)


def test_full_mutation_changes_exactly_one_gene(rng):
    original = [1, 1, 1]

    offspring = create_offspring(
        [original],
        np.array([18.4]),
        offspring_count=100,
        tournament_size=1,
        crossover_rate=0.0,
        mutation_rate=1.0,
        rng=rng,
    )

    for child in offspring:
        differences = sum(a != b for a, b in zip(original, child, strict=True))

        assert differences == 1
        assert child[-1] == 1


def test_offspring_generation_is_reproducible(
    example_instance,
    parent_population,
):
    costs = evaluate_population(example_instance, parent_population)

    def generate(seed):
        return create_offspring(
            parent_population,
            costs,
            offspring_count=50,
            tournament_size=3,
            crossover_rate=0.8,
            mutation_rate=0.2,
            rng=np.random.default_rng(seed),
        )

    assert generate(42) == generate(42)


@pytest.mark.parametrize(
    "parameter",
    ["crossover_rate", "mutation_rate"],
)
@pytest.mark.parametrize(
    "invalid_value",
    [-0.1, 1.1, np.nan, np.inf, True, "0.8"],
)
def test_invalid_variation_probability_is_rejected(
    parameter,
    invalid_value,
    rng,
):
    parameters = {
        "offspring_count": 4,
        "tournament_size": 1,
        "crossover_rate": 0.8,
        "mutation_rate": 0.2,
        "rng": rng,
    }

    parameters[parameter] = invalid_value

    with pytest.raises(ValueError):
        create_offspring(
            [[1, 1, 1]],
            np.array([18.4]),
            **parameters,
        )


@pytest.mark.parametrize(
    "offspring_count",
    [-1, 2.5, True],
)
def test_invalid_offspring_count_is_rejected(
    offspring_count,
    rng,
):
    with pytest.raises(ValueError):
        create_offspring(
            [[1, 1, 1]],
            np.array([18.4]),
            offspring_count,
            1,
            0.8,
            0.2,
            rng,
        )


def test_offspring_rejects_mismatched_costs(rng):
    with pytest.raises(ValueError):
        create_offspring(
            [[1, 1, 1], [2, 2, 1]],
            np.array([18.4]),
            2,
            1,
            0.8,
            0.2,
            rng,
        )


def test_offspring_rejects_empty_population(rng):
    with pytest.raises(ValueError):
        create_offspring(
            [],
            np.array([]),
            2,
            1,
            0.8,
            0.2,
            rng,
        )


def test_offspring_rejects_invalid_chromosome(rng):
    with pytest.raises(ValueError):
        create_offspring(
            [[1, 1, 1], [4, 1, 1]],
            np.array([18.4, 25.6]),
            2,
            1,
            0.8,
            0.2,
            rng,
        )


def test_offspring_rejects_inconsistent_chromosome_lengths(rng):
    with pytest.raises(ValueError):
        create_offspring(
            [[1, 1, 1], [1, 1]],
            np.array([18.4, 25.6]),
            2,
            1,
            0.8,
            0.2,
            rng,
        )


def test_offspring_rejects_nonfinite_costs(rng):
    with pytest.raises(ValueError):
        create_offspring(
            [[1, 1, 1]],
            np.array([np.nan]),
            2,
            1,
            0.8,
            0.2,
            rng,
        )


def test_offspring_rejects_invalid_tournament_size(rng):
    with pytest.raises(ValueError):
        create_offspring(
            [[1, 1, 1]],
            np.array([18.4]),
            2,
            2,
            0.8,
            0.2,
            rng,
        )


def test_crossover_mixes_genes_from_both_parents(rng):
    parents = [[1, 1, 1], [3, 2, 1]]
    costs = np.array([18.4, 25.6])

    def mixed_children(crossover_rate):
        children = create_offspring(parents, costs, 200, 1, crossover_rate, 0.0, rng)
        return sum(child not in parents for child in children)

    assert mixed_children(0.0) == 0
    assert mixed_children(1.0) > 0
