"""Settings and results for one genetic algorithm run."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal

import numpy as np

StopReason = Literal["budget", "stagnation"]
STOP_REASONS = ("budget", "stagnation")


def _require_integer(value: object, label: str, minimum: int) -> None:
    """Require a true integer (not a bool) that is at least `minimum`."""
    if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)) or value < minimum:
        raise ValueError(f"{label} must be an integer of at least {minimum}.")


def _require_probability(value: object, label: str) -> None:
    """Require a finite real number from 0 to 1."""
    if (
        not isinstance(value, Real)
        or isinstance(value, (bool, np.bool_))
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"{label} must be a finite number between 0 and 1.")


def _require_finite(value: object, label: str) -> None:
    """Require a finite real number."""
    if (
        not isinstance(value, Real)
        or isinstance(value, (bool, np.bool_))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{label} must be a finite number.")


@dataclass(frozen=True)
class GAConfig:
    """Settings for one genetic algorithm run.

    The budget is counted in fitness evaluations so that different algorithms
    can be compared fairly. Elites are copied with their known cost, so only
    offspring use up budget. `crossover_rate` is the chance that a pair of
    parents is crossed; `mutation_rate` is the chance that a child has one
    gene replaced.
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
        # Each setting on its own
        _require_integer(self.population_size, "Population size", 2)
        _require_integer(self.max_evaluations, "Evaluation budget", 1)
        _require_integer(self.tournament_size, "Tournament size", 1)
        _require_integer(self.elite_count, "Elite count", 0)
        _require_integer(self.seed, "Seed", 0)
        _require_probability(self.crossover_rate, "Crossover rate")
        _require_probability(self.mutation_rate, "Mutation rate")
        if self.stagnation_limit is not None:
            _require_integer(self.stagnation_limit, "Stagnation limit", 1)

        # Settings that depend on each other
        if self.max_evaluations < self.population_size:
            raise ValueError("Evaluation budget must cover the initial population.")
        if self.tournament_size > self.population_size:
            raise ValueError("Tournament size cannot exceed the population size.")
        if self.elite_count >= self.population_size:
            raise ValueError("Elite count must be smaller than the population size.")

    @property
    def offspring_per_generation(self) -> int:
        """Children created (and evaluated) in each generation."""
        return int(self.population_size - self.elite_count)

    @property
    def max_generations(self) -> int:
        """Whole generations that fit once the initial population is evaluated."""
        affordable = self.max_evaluations - self.population_size
        return int(affordable // self.offspring_per_generation)


@dataclass(frozen=True)
class GenerationStats:
    """Summary of one generation, used for convergence and diversity plots.

    Generation 0 is the random starting population. `best_so_far_cost` is the
    best cost seen in any generation up to and including this one.
    """

    generation: int
    evaluations: int
    best_cost: float
    mean_cost: float
    worst_cost: float
    best_so_far_cost: float
    unique_chromosomes: int

    def __post_init__(self) -> None:
        _require_integer(self.generation, "Generation", 0)
        _require_integer(self.evaluations, "Evaluations", 1)
        _require_integer(self.unique_chromosomes, "Unique chromosomes", 1)
        for label, cost in (
            ("Best cost", self.best_cost),
            ("Mean cost", self.mean_cost),
            ("Worst cost", self.worst_cost),
            ("Best-so-far cost", self.best_so_far_cost),
        ):
            _require_finite(cost, label)

            if cost <= 0:
                raise ValueError(f"{label} must be positive.")

        if not self.best_cost <= self.mean_cost <= self.worst_cost:
            raise ValueError("Costs must satisfy best <= mean <= worst.")

        if self.best_so_far_cost > self.best_cost:
            raise ValueError("Best-so-far cost cannot exceed this generation's best cost.")


@dataclass(frozen=True)
class GAResult:
    """Outcome of one genetic algorithm run, with the settings that produced it."""

    best_chromosome: tuple[int, ...]
    best_route: tuple[int, ...]
    best_cost: float
    runtime_seconds: float
    stopped_because: StopReason
    history: tuple[GenerationStats, ...]
    config: GAConfig

    def __post_init__(self) -> None:
        if not isinstance(self.config, GAConfig):
            raise ValueError("Config must be a GAConfig.")

        if not self.history or not all(isinstance(row, GenerationStats) for row in self.history):
            raise ValueError("History must be a non-empty sequence of GenerationStats.")

        if [row.generation for row in self.history] != list(range(len(self.history))):
            raise ValueError("History must list generations 0, 1, 2, ... in order.")

        if self.stopped_because not in STOP_REASONS:
            raise ValueError(f"Stop reason must be one of {STOP_REASONS}.")

        _require_finite(self.runtime_seconds, "Runtime")

        if self.runtime_seconds < 0:
            raise ValueError("Runtime cannot be negative.")

        _require_finite(self.best_cost, "Best cost")

        if self.best_cost <= 0:
            raise ValueError("Best cost must be positive.")

        if len(self.best_route) != len(self.best_chromosome) + 1:
            raise ValueError("A route must have exactly one more entry than its chromosome.")

        if self.best_cost != self.history[-1].best_so_far_cost:
            raise ValueError("Best cost must match the final best-so-far cost in the history.")

        # Verify that initialization is correctly accounted for.
        if self.history[0].evaluations != self.config.population_size:
            raise ValueError("Initial evaluations must equal the population size.")

        if self.history[0].best_so_far_cost != self.history[0].best_cost:
            raise ValueError("Initial best-so-far cost must equal the initial best cost.")

        # Verify each recorded generation.
        for row in self.history:
            if row.evaluations > self.config.max_evaluations:
                raise ValueError("Evaluation budget was exceeded.")

            if row.unique_chromosomes > self.config.population_size:
                raise ValueError("Unique chromosomes cannot exceed population size.")

        # Verify consistency between consecutive generations.
        for previous, current in zip(self.history[:-1], self.history[1:], strict=True):
            if current.evaluations <= previous.evaluations:
                raise ValueError("Evaluation counts must strictly increase.")

            expected_best = min(previous.best_so_far_cost, current.best_cost)

            if current.best_so_far_cost != expected_best:
                raise ValueError("Best-so-far history is inconsistent.")

            if self.config.elite_count > 0 and current.best_cost > previous.best_cost:
                raise ValueError("Best generation cost cannot increase with elitism.")

    @property
    def generations(self) -> int:
        """Generations completed after the initial population."""
        return len(self.history) - 1

    @property
    def evaluations(self) -> int:
        """Fitness evaluations used by the whole run."""
        return self.history[-1].evaluations

    @property
    def best_cost_history(self) -> np.ndarray:
        """Best-so-far cost after each generation (never increases)."""
        return np.array([row.best_so_far_cost for row in self.history])

    @property
    def mean_cost_history(self) -> np.ndarray:
        """Mean population cost in each generation."""
        return np.array([row.mean_cost for row in self.history])

    @property
    def unique_chromosome_history(self) -> np.ndarray:
        """Number of distinct chromosomes in each generation (a diversity measure)."""
        return np.array([row.unique_chromosomes for row in self.history])

    @property
    def evaluations_to_best(self) -> int:
        """Evaluations at the end of the generation first reaching the final best."""
        return next(
            row.evaluations for row in self.history if row.best_so_far_cost == self.best_cost
        )
