"""Settings, results, and execution of the TravOrder genetic algorithm."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np

from travorder.encoding import decode
from travorder.engine import (
    create_offspring,
    evaluate_population,
    select_elites,
)
from travorder.operators import initialize_population
from travorder.problem import TspInstance
from travorder.validation import (
    require_finite,
    require_integer,
    require_probability,
)

StopReason = Literal["budget", "stagnation"]
STOP_REASONS = ("budget", "stagnation")


@dataclass(frozen=True)
class GAConfig:
    """Settings for one genetic algorithm run.

    The budget is counted in fitness evaluations so that different
    algorithms can be compared fairly.

    Elites retain their known fitness, so only newly generated offspring
    consume additional evaluations.

    crossover_rate is the probability of crossing a pair of parents.
    mutation_rate is the probability of mutating an individual child.
    """

    population_size: int = 100
    max_evaluations: int = 10_000
    tournament_size: int = 3
    crossover_rate: float = 0.9
    mutation_rate: float = 0.2
    elite_count: int = 2
    stagnation_limit: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        # Validate individual settings.
        require_integer(self.population_size, "Population size", 2)
        require_integer(self.max_evaluations, "Evaluation budget", 1)
        require_integer(self.tournament_size, "Tournament size", 1)
        require_integer(self.elite_count, "Elite count", 0)
        require_integer(self.seed, "Seed", 0)

        require_probability(self.crossover_rate, "Crossover rate")
        require_probability(self.mutation_rate, "Mutation rate")

        if self.stagnation_limit is not None:
            require_integer(self.stagnation_limit, "Stagnation limit", 1)

        # Validate relationships between settings.
        if self.max_evaluations < self.population_size:
            raise ValueError("Evaluation budget must cover the initial population.")

        if self.tournament_size > self.population_size:
            raise ValueError("Tournament size cannot exceed the population size.")

        if self.elite_count >= self.population_size:
            raise ValueError("Elite count must be smaller than the population size.")

    @property
    def offspring_per_generation(self) -> int:
        """Number of newly evaluated children per generation."""
        return int(self.population_size - self.elite_count)

    @property
    def max_generations(self) -> int:
        """Whole generations affordable after initialization."""
        affordable = self.max_evaluations - self.population_size

        return int(affordable // self.offspring_per_generation)


@dataclass(frozen=True)
class GenerationStats:
    """Summary of one generation.

    Generation 0 represents the initial random population.
    Best-so-far cost is the lowest cost observed throughout
    the search up to and including this generation.
    """

    generation: int
    evaluations: int
    best_cost: float
    mean_cost: float
    worst_cost: float
    best_so_far_cost: float
    unique_chromosomes: int

    def __post_init__(self) -> None:
        require_integer(self.generation, "Generation", 0)
        require_integer(self.evaluations, "Evaluations", 1)
        require_integer(
            self.unique_chromosomes,
            "Unique chromosomes",
            1,
        )

        for label, cost in (
            ("Best cost", self.best_cost),
            ("Mean cost", self.mean_cost),
            ("Worst cost", self.worst_cost),
            ("Best-so-far cost", self.best_so_far_cost),
        ):
            require_finite(cost, label)

            if cost <= 0:
                raise ValueError(f"{label} must be positive.")

        # Allow negligible rounding differences in the mean.
        mean_below_best = self.mean_cost < self.best_cost and not math.isclose(
            self.mean_cost,
            self.best_cost,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )

        mean_above_worst = self.mean_cost > self.worst_cost and not math.isclose(
            self.mean_cost,
            self.worst_cost,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )

        if self.best_cost > self.worst_cost or mean_below_best or mean_above_worst:
            raise ValueError("Costs must satisfy best <= mean <= worst.")

        if self.best_so_far_cost > self.best_cost:
            raise ValueError("Best-so-far cost cannot exceed this generation's best cost.")


@dataclass(frozen=True)
class GAResult:
    """Outcome of one genetic algorithm run.

    history records population statistics after each generation.

    evaluation_best_cost_history records the cumulative minimum
    after every fitness evaluation. An empty evaluation history
    is supported for legacy result objects constructed manually.
    """

    best_chromosome: tuple[int, ...]
    best_route: tuple[int, ...]
    best_cost: float
    runtime_seconds: float
    stopped_because: StopReason
    history: tuple[GenerationStats, ...]
    config: GAConfig
    evaluation_best_cost_history: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.config, GAConfig):
            raise ValueError("Config must be a GAConfig.")

        if not self.history or not all(isinstance(row, GenerationStats) for row in self.history):
            raise ValueError("History must be a non-empty sequence of GenerationStats.")

        if [row.generation for row in self.history] != list(range(len(self.history))):
            raise ValueError("History must list generations 0, 1, 2, ... in order.")

        if self.stopped_because not in STOP_REASONS:
            raise ValueError(f"Stop reason must be one of {STOP_REASONS}.")

        require_finite(self.runtime_seconds, "Runtime")

        if self.runtime_seconds < 0:
            raise ValueError("Runtime cannot be negative.")

        require_finite(self.best_cost, "Best cost")

        if self.best_cost <= 0:
            raise ValueError("Best cost must be positive.")

        if len(self.best_route) != len(self.best_chromosome) + 1:
            raise ValueError("A route must have exactly one more entry than its chromosome.")

        if self.best_cost != self.history[-1].best_so_far_cost:
            raise ValueError("Best cost must match the final best-so-far cost in the history.")

        # Validate generation-zero accounting.
        if self.history[0].evaluations != self.config.population_size:
            raise ValueError("Initial evaluations must equal the population size.")

        if self.history[0].best_so_far_cost != self.history[0].best_cost:
            raise ValueError("Initial best-so-far cost must equal the initial best cost.")

        # Validate individual generation records.
        for row in self.history:
            if row.evaluations > self.config.max_evaluations:
                raise ValueError("Evaluation budget was exceeded.")

            if row.unique_chromosomes > self.config.population_size:
                raise ValueError("Unique chromosomes cannot exceed population size.")

        # Validate relationships between consecutive generations.
        for previous, current in zip(
            self.history[:-1],
            self.history[1:],
            strict=True,
        ):
            if current.evaluations <= previous.evaluations:
                raise ValueError("Evaluation counts must strictly increase.")

            expected_evaluations = previous.evaluations + self.config.offspring_per_generation

            if current.evaluations != expected_evaluations:
                raise ValueError(
                    "Each generation must evaluate exactly "
                    "offspring_per_generation new individuals."
                )

            expected_best = min(
                previous.best_so_far_cost,
                current.best_cost,
            )

            if current.best_so_far_cost != expected_best:
                raise ValueError("Best-so-far history is inconsistent.")

            if self.config.elite_count > 0 and current.best_cost > previous.best_cost:
                raise ValueError("Best generation cost cannot increase with elitism.")

        # Validate exact evaluation-level history when supplied.
        if len(self.evaluation_best_cost_history) > 0:
            evaluation_costs = np.asarray(
                self.evaluation_best_cost_history,
                dtype=float,
            )

            if evaluation_costs.shape != (self.evaluations,):
                raise ValueError("Evaluation history must contain one cost per evaluation.")

            if not np.isfinite(evaluation_costs).all():
                raise ValueError("Evaluation history must contain finite costs.")

            if np.any(evaluation_costs <= 0):
                raise ValueError("Evaluation history costs must be positive.")

            if np.any(np.diff(evaluation_costs) > 0):
                raise ValueError("Evaluation best-so-far costs cannot increase.")

            if evaluation_costs[-1] != self.best_cost:
                raise ValueError("Final evaluation cost must match the best cost.")

            for row in self.history:
                if evaluation_costs[row.evaluations - 1] != row.best_so_far_cost:
                    raise ValueError("Generation history and evaluation history disagree.")

    @property
    def generations(self) -> int:
        """Completed generations after initialization."""
        return len(self.history) - 1

    @property
    def evaluations(self) -> int:
        """Total number of fitness evaluations."""
        return self.history[-1].evaluations

    @property
    def evaluation_history(self) -> np.ndarray:
        """Evaluation count at the end of each generation."""
        return np.array([row.evaluations for row in self.history])

    @property
    def best_cost_history(self) -> np.ndarray:
        """Global best-so-far cost after each generation."""
        return np.array([row.best_so_far_cost for row in self.history])

    @property
    def mean_cost_history(self) -> np.ndarray:
        """Mean population cost after each generation."""
        return np.array([row.mean_cost for row in self.history])

    @property
    def worst_cost_history(self) -> np.ndarray:
        """Worst population cost after each generation."""
        return np.array([row.worst_cost for row in self.history])

    @property
    def unique_chromosome_history(self) -> np.ndarray:
        """Number of distinct chromosomes per generation."""
        return np.array([row.unique_chromosomes for row in self.history])

    @property
    def diversity_history(self) -> np.ndarray:
        """Proportion of distinct chromosomes per generation."""
        return self.unique_chromosome_history / self.config.population_size

    @property
    def evaluations_to_best(self) -> int:
        """First evaluation reaching the final best cost.

        For legacy results without evaluation-level history,
        return the end of the generation reaching that cost.
        """

        if len(self.evaluation_best_cost_history) > 0:
            return self.evaluation_best_cost_history.index(self.best_cost) + 1

        return next(
            row.evaluations for row in self.history if row.best_so_far_cost == self.best_cost
        )


def has_improved(
    previous_best: float,
    new_best: float,
) -> bool:
    """Return True for reductions exceeding numerical noise."""
    return new_best < previous_best - 1e-9 * max(1.0, abs(previous_best))


def _generation_stats(
    generation: int,
    evaluations: int,
    population: list[list[int]],
    costs: np.ndarray,
    best_so_far_cost: float,
) -> GenerationStats:
    """Summarize the current population."""

    return GenerationStats(
        generation=generation,
        evaluations=evaluations,
        best_cost=float(costs.min()),
        mean_cost=float(costs.mean()),
        worst_cost=float(costs.max()),
        best_so_far_cost=best_so_far_cost,
        unique_chromosomes=len({tuple(chromosome) for chromosome in population}),
    )


def run_ga(
    instance: TspInstance,
    config: GAConfig,
) -> GAResult:
    """Evolve distance-ranked chromosomes under an evaluation budget."""

    if not isinstance(config, GAConfig):
        raise ValueError("Config must be a GAConfig.")

    start_time = time.perf_counter()
    rng = np.random.default_rng(config.seed)

    # Generation 0: initialize and evaluate the population.
    population = initialize_population(
        instance.city_count,
        config.population_size,
        rng,
    )

    costs = evaluate_population(instance, population)

    evaluations = len(population)

    # Record the best cost after each initial fitness evaluation.
    evaluation_best_cost_history = np.minimum.accumulate(costs).tolist()

    # Identify the initial global best solution.
    best_index = int(np.argmin(costs))

    best_chromosome = tuple(population[best_index])
    best_cost = float(costs[best_index])

    # Record generation-zero statistics.
    history = [
        _generation_stats(
            generation=0,
            evaluations=evaluations,
            population=population,
            costs=costs,
            best_so_far_cost=best_cost,
        )
    ]

    stagnant_generations = 0
    stopped_because: StopReason = "budget"

    # Evolve only complete generations.
    for generation in range(1, config.max_generations + 1):
        previous_best_cost = best_cost

        # Preserve elite chromosomes and their known fitness.
        elites, elite_costs = select_elites(
            population,
            costs,
            config.elite_count,
        )

        # Generate offspring through selection and variation.
        children = create_offspring(
            population,
            costs,
            config.offspring_per_generation,
            config.tournament_size,
            config.crossover_rate,
            config.mutation_rate,
            rng,
        )

        # Only offspring consume new fitness evaluations.
        child_costs = evaluate_population(
            instance,
            children,
        )

        evaluations += len(children)

        # Extend the global best history for each new evaluation.
        child_best_history = np.minimum.accumulate(np.concatenate(([best_cost], child_costs)))[1:]

        evaluation_best_cost_history.extend(child_best_history.tolist())

        # Replace the population with elites and offspring.
        population = [*elites, *children]

        costs = np.concatenate((elite_costs, child_costs))

        # Update the global best using exact cost comparisons.
        generation_best_index = int(np.argmin(costs))

        if costs[generation_best_index] < best_cost:
            best_cost = float(costs[generation_best_index])

            best_chromosome = tuple(population[generation_best_index])

        # Record this generation's population statistics.
        history.append(
            _generation_stats(
                generation=generation,
                evaluations=evaluations,
                population=population,
                costs=costs,
                best_so_far_cost=best_cost,
            )
        )

        # Ignore negligible floating-point noise for stagnation.
        if has_improved(previous_best_cost, best_cost):
            stagnant_generations = 0
        else:
            stagnant_generations += 1

        # Stop early only if additional generations remain affordable.
        if (
            config.stagnation_limit is not None
            and stagnant_generations >= config.stagnation_limit
            and generation < config.max_generations
        ):
            stopped_because = "stagnation"
            break

    # Decode the best chromosome without evaluating its fitness again.
    best_route = tuple(decode(instance, best_chromosome))

    return GAResult(
        best_chromosome=best_chromosome,
        best_route=best_route,
        best_cost=best_cost,
        runtime_seconds=time.perf_counter() - start_time,
        stopped_because=stopped_because,
        history=tuple(history),
        config=config,
        evaluation_best_cost_history=tuple(evaluation_best_cost_history),
    )
