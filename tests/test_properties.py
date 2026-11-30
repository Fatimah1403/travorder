"""Property-based tests: rules that must hold for every valid input.

Instead of checking a few hand-picked examples, hypothesis generates many
inputs, and any failure is shrunk to the smallest input that still fails.
"""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from travorder.baselines import brute_force
from travorder.encoding import decode, encode, gene_upper_bounds, validate_chromosome
from travorder.engine import (
    create_offspring,
    evaluate_population,
    select_elites,
    tournament_selection,
)
from travorder.metrics import (
    best_cost_at_evaluation,
    generations_until_diversity_at_most,
    optimality_gap_percent,
)
from travorder.operators import bounded_mutation, random_chromosome, single_point_crossover
from travorder.permutation_ga import order_crossover, permutation_ga, swap_mutation
from travorder.problem import TspInstance
from travorder.solver import GAConfig, has_improved, run_ga

property_settings = settings(max_examples=100, deadline=None)
slow_property_settings = settings(max_examples=25, deadline=None)

seeds = st.integers(min_value=0, max_value=10_000)
city_counts = st.integers(min_value=2, max_value=12)
unit_interval = st.floats(min_value=0.0, max_value=1.0)
positive_costs = st.floats(min_value=0.1, max_value=1_000.0)


def build_instance(city_count, seed):
    return TspInstance.random_euclidean(city_count, np.random.default_rng(seed))


# Strategies


@st.composite
def chromosomes(draw, city_count):
    return [draw(st.integers(1, int(bound))) for bound in range(city_count - 1, 0, -1)]


@st.composite
def sized_chromosomes(draw):
    city_count = draw(city_counts)
    return city_count, draw(chromosomes(city_count))


@st.composite
def instances_with_chromosomes(draw):
    city_count = draw(city_counts)
    instance = build_instance(city_count, draw(seeds))
    return instance, draw(chromosomes(city_count))


@st.composite
def instances_with_routes(draw):
    city_count = draw(city_counts)
    instance = build_instance(city_count, draw(seeds))
    others = draw(st.permutations(range(1, city_count)))
    return instance, [0, *others]


@st.composite
def chromosome_pairs(draw):
    city_count = draw(city_counts)
    return city_count, draw(chromosomes(city_count)), draw(chromosomes(city_count))


@st.composite
def permutation_pairs(draw):
    length = draw(st.integers(min_value=1, max_value=12))
    cities = list(range(1, length + 1))
    return draw(st.permutations(cities)), draw(st.permutations(cities))


@st.composite
def configurations(draw):
    population_size = draw(st.integers(min_value=2, max_value=15))
    return GAConfig(
        population_size=population_size,
        max_evaluations=draw(st.integers(population_size, population_size + 200)),
        tournament_size=draw(st.integers(1, population_size)),
        crossover_rate=draw(unit_interval),
        mutation_rate=draw(unit_interval),
        elite_count=draw(st.integers(0, population_size - 1)),
        seed=draw(seeds),
    )


non_increasing_histories = st.lists(positive_costs, min_size=1, max_size=50).map(
    lambda costs: np.minimum.accumulate(costs).tolist()
)


# Encoding


@property_settings
@given(instances_with_chromosomes())
def test_every_chromosome_decodes_to_a_valid_route(case):
    instance, chromosome = case

    route = decode(instance, chromosome)

    instance.validate_route(route)
    assert route[0] == 0


@property_settings
@given(instances_with_routes())
def test_every_route_has_exactly_one_chromosome(case):
    instance, route = case

    genes = encode(instance, route)

    validate_chromosome(genes, instance.city_count)
    assert decode(instance, genes) == route


@property_settings
@given(instances_with_chromosomes())
def test_decoding_then_encoding_returns_the_chromosome(case):
    instance, chromosome = case

    assert encode(instance, decode(instance, chromosome)) == chromosome


@property_settings
@given(instances_with_routes())
def test_a_route_and_its_mirror_image_have_the_same_length(case):
    instance, route = case
    mirror = [route[0], *reversed(route[1:])]

    assert instance.route_length(mirror) == pytest.approx(instance.route_length(route), rel=1e-12)


# Operators


@property_settings
@given(chromosome_pairs(), seeds)
def test_crossover_swaps_the_tails_of_the_parents_at_one_cut(pair, seed):
    city_count, parent_a, parent_b = pair

    child_a, child_b = single_point_crossover(parent_a, parent_b, np.random.default_rng(seed))

    validate_chromosome(child_a, city_count)
    validate_chromosome(child_b, city_count)

    length = len(parent_a)
    if length == 1:
        assert (child_a, child_b) == (parent_a, parent_b)
    else:
        assert any(
            child_a == parent_a[:cut] + parent_b[cut:]
            and child_b == parent_b[:cut] + parent_a[cut:]
            for cut in range(1, length)
        )


@property_settings
@given(chromosome_pairs(), st.data())
def test_explicit_crossover_cut(pair, data):
    city_count, a, b = pair
    if city_count == 2:
        return
    cut = data.draw(st.integers(1, len(a) - 1))
    original_a, original_b = a.copy(), b.copy()
    first, second = single_point_crossover(a, b, np.random.default_rng(0), cut_point=cut)
    assert first == original_a[:cut] + original_b[cut:]
    assert second == original_b[:cut] + original_a[cut:]
    assert a == original_a and b == original_b


@property_settings
@given(sized_chromosomes(), seeds)
def test_mutation_changes_at_most_one_gene_and_stays_in_bounds(case, seed):
    city_count, chromosome = case
    original = list(chromosome)

    mutated = bounded_mutation(chromosome, np.random.default_rng(seed))

    validate_chromosome(mutated, city_count)
    assert sum(a != b for a, b in zip(original, mutated, strict=True)) == (city_count > 2)
    assert chromosome == original


@property_settings
@given(st.integers(3, 12), st.data())
def test_mutation_changes_requested_position(city_count, data):
    chromosome = data.draw(chromosomes(city_count))
    position = data.draw(st.integers(0, city_count - 3))
    original = chromosome.copy()
    mutated = bounded_mutation(chromosome, np.random.default_rng(0), position=position)
    assert [i for i, (a, b) in enumerate(zip(original, mutated, strict=True)) if a != b] == [
        position
    ]
    validate_chromosome(mutated, city_count)
    assert chromosome == original


@property_settings
@given(st.data())
def test_offspring_are_valid_chromosomes_for_any_settings(data):
    city_count = data.draw(st.integers(2, 10))
    instance = build_instance(city_count, data.draw(seeds))
    population_size = data.draw(st.integers(2, 20))
    population = [data.draw(chromosomes(city_count)) for _ in range(population_size)]
    costs = evaluate_population(instance, population)
    offspring_count = data.draw(st.integers(0, 40))

    children = create_offspring(
        population,
        costs,
        offspring_count,
        data.draw(st.integers(1, population_size)),
        data.draw(unit_interval),
        data.draw(unit_interval),
        np.random.default_rng(data.draw(seeds)),
    )

    assert len(children) == offspring_count
    for child in children:
        validate_chromosome(child, city_count)


# Selection


@property_settings
@given(st.lists(positive_costs, min_size=2, max_size=30), st.data())
def test_elites_are_the_cheapest_individuals_with_their_own_costs(costs, data):
    elite_count = data.draw(st.integers(0, len(costs) - 1))
    population = [[index] for index in range(len(costs))]

    elites, elite_costs = select_elites(population, np.array(costs), elite_count)

    assert list(elite_costs) == sorted(costs)[:elite_count]
    for elite, cost in zip(elites, elite_costs, strict=True):
        assert costs[elite[0]] == cost


@property_settings
@given(st.lists(positive_costs, min_size=1, max_size=30, unique=True), seeds)
def test_the_best_individual_always_wins_a_full_tournament(costs, seed):
    winner = tournament_selection(np.array(costs), len(costs), np.random.default_rng(seed))

    assert costs[winner] == min(costs)


@property_settings
@given(st.lists(positive_costs, min_size=2, max_size=30, unique=True), st.data())
def test_the_worst_individual_never_wins_a_tournament_of_two_or_more(costs, data):
    tournament_size = data.draw(st.integers(2, len(costs)))
    seed = data.draw(seeds)

    winner = tournament_selection(np.array(costs), tournament_size, np.random.default_rng(seed))

    assert costs[winner] != max(costs)


# The complete algorithm


@property_settings
@given(configurations())
def test_the_budget_formula_uses_as_many_whole_generations_as_affordable(config):
    spent = config.population_size + config.max_generations * config.offspring_per_generation
    one_more = spent + config.offspring_per_generation

    assert spent <= config.max_evaluations < one_more


@slow_property_settings
@given(configurations(), st.integers(2, 7), seeds)
def test_run_ga_invariants_hold_for_any_valid_configuration(config, city_count, instance_seed):
    instance = build_instance(city_count, instance_seed)

    result = run_ga(instance, config)

    # GAResult validates its own history, so a result at all is already a check.
    expected = config.population_size + config.max_generations * config.offspring_per_generation
    assert result.evaluations == expected <= config.max_evaluations
    assert result.generations == config.max_generations
    assert result.best_cost == min(row.best_cost for row in result.history)
    instance.validate_route(result.best_route)
    assert instance.route_length(result.best_route) == pytest.approx(result.best_cost)
    assert result.best_cost >= brute_force(instance).best_cost - 1e-9
    assert run_ga(instance, config).history == result.history


@slow_property_settings
@given(configurations(), st.integers(2, 8), seeds)
def test_both_genetic_algorithms_always_spend_the_same_evaluations(
    config, city_count, instance_seed
):
    instance = build_instance(city_count, instance_seed)

    travorder = run_ga(instance, config)
    baseline = permutation_ga(instance, config)

    assert travorder.evaluations == baseline.evaluations <= config.max_evaluations


# Permutation operators


@property_settings
@given(permutation_pairs(), seeds)
def test_order_crossover_preserves_permutations(pair, seed):
    a, b = map(list, pair)
    original_a, original_b = a.copy(), b.copy()
    first, second = order_crossover(a, b, np.random.default_rng(seed))
    assert sorted(first) == sorted(second) == sorted(original_a)
    assert a == original_a and b == original_b


@property_settings
@given(st.permutations(range(1, 13)), seeds)
def test_swap_mutation_exchanges_exactly_two_cities(permutation, seed):
    mutated = swap_mutation(permutation, np.random.default_rng(seed))

    assert sorted(mutated) == sorted(permutation)
    assert sum(a != b for a, b in zip(permutation, mutated, strict=True)) == 2


# Measurements


@property_settings
@given(non_increasing_histories, st.integers(1, 80), st.integers(1, 80))
def test_best_cost_never_rises_as_more_evaluations_are_allowed(history, first, second):
    earlier, later = sorted((first, second))

    assert best_cost_at_evaluation(history, later) <= best_cost_at_evaluation(history, earlier)


@property_settings
@given(non_increasing_histories, st.integers(1, 80))
def test_best_cost_is_the_recorded_value_or_the_final_one(history, evaluation):
    expected = history[min(evaluation, len(history)) - 1]

    assert best_cost_at_evaluation(history, evaluation) == expected


@property_settings
@given(st.lists(st.floats(min_value=0.01, max_value=1.0), min_size=1, max_size=40), unit_interval)
def test_diversity_threshold_marks_the_first_crossing(history, threshold):
    generation = generations_until_diversity_at_most(history, threshold)

    if generation is None:
        assert all(value > threshold for value in history)
    else:
        assert history[generation] <= threshold
        assert all(value > threshold for value in history[:generation])


@property_settings
@given(positive_costs, st.floats(min_value=0.0, max_value=5.0))
def test_gap_equals_the_relative_excess_as_a_percentage(optimum, excess):
    gap = optimality_gap_percent(optimum * (1 + excess), optimum)

    assert gap >= 0
    assert gap == pytest.approx(100 * excess, abs=1e-6)


@property_settings
@given(positive_costs, st.floats(min_value=0.0, max_value=1e-12))
def test_rounding_noise_is_never_an_improvement(cost, noise):
    assert not has_improved(cost, cost * (1 - noise))


@property_settings
@given(positive_costs, st.floats(min_value=1e-6, max_value=0.9))
def test_a_visible_reduction_is_always_an_improvement(cost, reduction):
    assert has_improved(cost, cost * (1 - reduction))


@property_settings
@given(positive_costs, positive_costs)
def test_improvement_is_a_strict_one_way_relation(first, second):
    assert not has_improved(first, first)

    if has_improved(first, second):
        assert second < first
        assert not has_improved(second, first)


@property_settings
@given(instances_with_chromosomes(), st.data())
def test_round_trip_with_arbitrary_start(case, data):
    instance, chromosome = case
    start = data.draw(st.integers(0, instance.city_count - 1))
    route = decode(instance, chromosome, start_city=start)
    assert route[0] == start
    assert sorted(route) == list(range(instance.city_count))
    assert encode(instance, route, start_city=start) == chromosome
    others = data.draw(st.permutations([i for i in range(instance.city_count) if i != start]))
    route = [start, *others]
    assert decode(instance, encode(instance, route, start_city=start), start_city=start) == route


@property_settings
@given(sized_chromosomes(), st.data())
def test_invalid_rank_is_rejected(case, data):
    city_count, chromosome = case
    position = data.draw(st.integers(0, len(chromosome) - 1))
    chromosome[position] = data.draw(st.sampled_from([0, city_count - position]))
    with pytest.raises(ValueError):
        validate_chromosome(chromosome, city_count)


@property_settings
@given(city_counts, seeds)
def test_random_chromosome_respects_independent_bounds(city_count, seed):
    chromosome = random_chromosome(city_count, np.random.default_rng(seed))
    assert len(chromosome) == city_count - 1
    assert all(
        1 <= gene <= bound
        for gene, bound in zip(chromosome, range(city_count - 1, 0, -1), strict=True)
    )
    np.testing.assert_array_equal(gene_upper_bounds(city_count), np.arange(city_count - 1, 0, -1))


def test_tied_distances_are_rejected():
    instance = TspInstance(("A", "B", "C"), np.ones((3, 3)) - np.eye(3), None)
    assert not instance.has_unique_distances()
    with pytest.raises(ValueError, match="unique distances"):
        decode(instance, [1, 1])
    with pytest.raises(ValueError, match="unique distances"):
        encode(instance, [0, 1, 2])


@slow_property_settings
@given(configurations(), st.integers(2, 7), seeds)
def test_solver_convergence_and_diversity(config, city_count, instance_seed):
    instance = build_instance(city_count, instance_seed)
    result = run_ga(instance, config)
    history = np.asarray(result.evaluation_best_cost_history)
    assert len(history) == result.evaluations
    assert np.all(np.isfinite(history)) and np.all(history > 0)
    assert np.all(np.diff(history) <= 0)
    assert history[-1] == result.best_cost
    assert result.evaluations_to_best == int(np.flatnonzero(history == result.best_cost)[0]) + 1
    assert tuple(decode(instance, result.best_chromosome)) == result.best_route
    counts = np.asarray(result.unique_chromosome_history)
    assert np.all((counts >= 1) & (counts <= config.population_size))
    assert np.all(counts <= math.factorial(city_count - 1))
    np.testing.assert_allclose(result.diversity_history, counts / config.population_size)
    costs = np.array([row.best_cost for row in result.history])
    np.testing.assert_array_equal(result.best_cost_history, np.minimum.accumulate(costs))
    if config.elite_count:
        assert np.all(np.diff(costs) <= 0)
    assert result.stopped_because == "budget"
