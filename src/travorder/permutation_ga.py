"""Conventional permutation genetic algorithm, used as a baseline for TravOrder."""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from travorder.baselines import START_CITY, BaselineResult, BestSoFar
from travorder.engine import select_elites, tournament_selection
from travorder.problem import TspInstance
from travorder.solver import GAConfig, has_improved
from travorder.validation import require_integer, require_probability


def _validate_permutation(
    permutation: Sequence[int],
    label: str,
) -> None:
    """Require distinct positive city indices (city 0 is the fixed start)."""
    if len(permutation) == 0:
        raise ValueError(f"{label} must not be empty.")

    for city in permutation:
        require_integer(city, f"{label} city", 1)

    if len(set(permutation)) != len(permutation):
        raise ValueError(f"{label} must not repeat a city.")


def initialize_permutation_population(
    city_count: int,
    population_size: int,
    rng: np.random.Generator,
) -> list[list[int]]:
    """Create random orderings of cities 1..n-1."""
    require_integer(city_count, "City count", 2)
    require_integer(population_size, "Population size", 1)

    return [(rng.permutation(city_count - 1) + 1).tolist() for _ in range(population_size)]


def _order_crossover_child(
    slice_parent: Sequence[int],
    fill_parent: Sequence[int],
    start: int,
    stop: int,
) -> list[int]:
    """Construct one offspring using order crossover."""
    length = len(slice_parent)
    child = list(slice_parent)

    # Preserve the selected slice.
    kept = set(slice_parent[start:stop])

    # Read the other parent circularly, starting after the slice.
    fill_order = [fill_parent[(stop + step) % length] for step in range(length)]

    # Exclude cities that are already present in the copied slice.
    fill_cities = [city for city in fill_order if city not in kept]

    # Fill the positions outside the preserved slice.
    for step, city in enumerate(fill_cities):
        child[(stop + step) % length] = city

    return child


def order_crossover(
    parent_a: Sequence[int],
    parent_b: Sequence[int],
    rng: np.random.Generator,
    cut_points: tuple[int, int] | None = None,
) -> tuple[list[int], list[int]]:
    """Preserve one parent's slice and fill using the other's order."""
    _validate_permutation(parent_a, "Parent A")
    _validate_permutation(parent_b, "Parent B")

    if set(parent_a) != set(parent_b):
        raise ValueError("Parents must visit the same cities.")

    length = len(parent_a)

    if cut_points is None:
        start, stop = sorted(
            int(cut)
            for cut in rng.choice(
                length + 1,
                size=2,
                replace=False,
            )
        )
    else:
        if len(cut_points) != 2:
            raise ValueError("Exactly two cut points are required.")

        start, stop = cut_points

        require_integer(start, "Slice start", 0)
        require_integer(stop, "Slice end", 1)

        if not start < stop <= length:
            raise ValueError("Cut points must satisfy 0 <= start < end <= length.")

    return (
        _order_crossover_child(parent_a, parent_b, start, stop),
        _order_crossover_child(parent_b, parent_a, start, stop),
    )


def swap_mutation(
    permutation: Sequence[int],
    rng: np.random.Generator,
    positions: tuple[int, int] | None = None,
) -> list[int]:
    """Return a copy with the cities at two positions exchanged."""
    _validate_permutation(permutation, "Permutation")

    mutated = list(permutation)

    if positions is not None:
        if len(positions) != 2:
            raise ValueError("Exactly two swap positions are required.")

        first, second = positions

        for position in (first, second):
            require_integer(position, "Position", 0)

            if position >= len(mutated):
                raise ValueError("Positions must lie inside the permutation.")

        if first == second:
            raise ValueError("Positions must be different.")

    elif len(mutated) < 2:
        # A two-city TSP has only one non-start city.
        return mutated

    else:
        first, second = (
            int(position)
            for position in rng.choice(
                len(mutated),
                size=2,
                replace=False,
            )
        )

    mutated[first], mutated[second] = (
        mutated[second],
        mutated[first],
    )

    return mutated


def create_permutation_offspring(
    population: Sequence[Sequence[int]],
    costs: np.ndarray,
    offspring_count: int,
    tournament_size: int,
    crossover_rate: float,
    mutation_rate: float,
    rng: np.random.Generator,
) -> list[list[int]]:
    """Generate offspring through selection, crossover and mutation."""
    require_integer(offspring_count, "Offspring count", 0)
    require_integer(tournament_size, "Tournament size", 1)

    require_probability(crossover_rate, "Crossover rate")
    require_probability(mutation_rate, "Mutation rate")

    if len(population) == 0:
        raise ValueError("Population must not be empty.")

    costs = np.asarray(costs, dtype=float)

    if costs.shape != (len(population),):
        raise ValueError("There must be one cost per population member.")

    if not np.isfinite(costs).all():
        raise ValueError("Population costs must be finite.")

    if tournament_size > len(population):
        raise ValueError("Tournament size cannot exceed population size.")

    expected_cities = set(population[0])

    for permutation in population:
        _validate_permutation(permutation, "Population member")

        if set(permutation) != expected_cities:
            raise ValueError("All population members must visit the same cities.")

    offspring: list[list[int]] = []

    while len(offspring) < offspring_count:
        # Select two parents independently.
        index_a = tournament_selection(
            costs,
            tournament_size,
            rng,
        )

        index_b = tournament_selection(
            costs,
            tournament_size,
            rng,
        )

        parent_a = population[index_a]
        parent_b = population[index_b]

        # Apply crossover probabilistically.
        if rng.random() < crossover_rate:
            child_a, child_b = order_crossover(
                parent_a,
                parent_b,
                rng,
            )
        else:
            child_a = list(parent_a)
            child_b = list(parent_b)

        # Apply mutation independently to each required child.
        for child in (child_a, child_b):
            if len(offspring) == offspring_count:
                break

            if rng.random() < mutation_rate:
                child = swap_mutation(child, rng)

            offspring.append(child)

    return offspring


def _evaluate_permutation_population(
    instance: TspInstance,
    population: Sequence[Sequence[int]],
    best: BestSoFar,
) -> np.ndarray:
    """Evaluate each permutation and record its fitness exactly once."""
    costs = []

    for permutation in population:
        route = [START_CITY, *permutation]

        cost = instance.route_length(route)

        best.record(route, cost)
        costs.append(cost)

    return np.asarray(costs, dtype=float)


def permutation_ga(
    instance: TspInstance,
    config: GAConfig,
) -> BaselineResult:
    """Run a permutation GA under the configured evaluation budget."""
    if not isinstance(config, GAConfig):
        raise ValueError("Config must be a GAConfig.")

    start_time = time.perf_counter()

    rng = np.random.default_rng(config.seed)

    best = BestSoFar()

    # Generation 0: initialize and evaluate the population.
    population = initialize_permutation_population(
        instance.city_count,
        config.population_size,
        rng,
    )

    costs = _evaluate_permutation_population(
        instance,
        population,
        best,
    )

    stagnant_generations = 0

    # Only complete generations are permitted.
    for _ in range(config.max_generations):
        previous_best_cost = best.cost

        # Preserve elite chromosomes and their known fitness.
        elites, elite_costs = select_elites(
            population,
            costs,
            config.elite_count,
        )

        # Generate children from the current population.
        offspring = create_permutation_offspring(
            population=population,
            costs=costs,
            offspring_count=config.offspring_per_generation,
            tournament_size=config.tournament_size,
            crossover_rate=config.crossover_rate,
            mutation_rate=config.mutation_rate,
            rng=rng,
        )

        # Evaluate only the new offspring.
        offspring_costs = _evaluate_permutation_population(
            instance,
            offspring,
            best,
        )

        # Generational replacement.
        population = [*elites, *offspring]

        costs = np.concatenate((elite_costs, offspring_costs))

        # Check whether the global best solution improved.
        if has_improved(previous_best_cost, best.cost):
            stagnant_generations = 0
        else:
            stagnant_generations += 1

        # Optional early stopping.
        if config.stagnation_limit is not None and stagnant_generations >= config.stagnation_limit:
            break

    return best.result("permutation_ga", start_time)
