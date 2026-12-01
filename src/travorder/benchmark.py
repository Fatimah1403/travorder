"""Instance sets and parameter tuning for the experiments."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from travorder.baselines import nearest_neighbour
from travorder.problem import TspInstance
from travorder.solver import GAConfig
from travorder.validation import require_integer

# Instances for choosing settings and instances for reporting results use disjoint seed ranges,
# so a setting can never be chosen on the very problems it is later scored on.
TUNING_FIRST_SEED = 10_000
REPORTING_FIRST_SEED = 20_000
MAX_INSTANCES_PER_SET = REPORTING_FIRST_SEED - TUNING_FIRST_SEED


class HasBestCost(Protocol):
    """Any result that reports the best route length it found."""

    best_cost: float


Algorithm = Callable[[TspInstance, GAConfig], HasBestCost]


def generate_instances(city_count: int, count: int, first_seed: int) -> list[TspInstance]:
    """Create `count` random Euclidean instances from consecutive seeds."""
    require_integer(city_count, "City count", 2)
    require_integer(count, "Instance count", 1)
    require_integer(first_seed, "First seed", 0)

    if count > MAX_INSTANCES_PER_SET:
        raise ValueError(f"At most {MAX_INSTANCES_PER_SET} instances fit in one seed range.")

    return [
        TspInstance.random_euclidean(city_count, np.random.default_rng(first_seed + index))
        for index in range(count)
    ]


def tuning_instances(city_count: int, count: int = 5) -> list[TspInstance]:
    """Instances used only for choosing algorithm settings."""
    return generate_instances(city_count, count, TUNING_FIRST_SEED)


def reporting_instances(city_count: int, count: int = 10) -> list[TspInstance]:
    """Instances used only for reporting final results."""
    return generate_instances(city_count, count, REPORTING_FIRST_SEED)


def relative_cost(cost: float, reference_cost: float) -> float:
    """Express a route length as a multiple of a reference length (below 1 beats it)."""
    if not (math.isfinite(cost) and math.isfinite(reference_cost)):
        raise ValueError("Costs must be finite.")

    if cost <= 0 or reference_cost <= 0:
        raise ValueError("Costs must be positive.")

    return cost / reference_cost


@dataclass(frozen=True)
class TuningRecord:
    """How one setting performed across every tuning instance and seed."""

    settings: Mapping[str, float | int]
    mean_relative_cost: float
    standard_error: float
    runs: int


def settings_grid(grid: Mapping[str, Sequence[float | int]]) -> list[dict[str, float | int]]:
    """Expand {"name": [values]} into every combination, in a stable order."""
    if not grid:
        raise ValueError("The grid needs at least one setting.")

    for name, values in grid.items():
        if len(values) == 0:
            raise ValueError(f"The grid has no values for {name}.")

    names = list(grid)
    return [dict(zip(names, combo, strict=True)) for combo in itertools.product(*grid.values())]


def tune(
    algorithm: Algorithm,
    instances: Sequence[TspInstance],
    base_config: GAConfig,
    grid: Mapping[str, Sequence[float | int]],
    seeds: Sequence[int],
) -> list[TuningRecord]:
    """Score every setting in the grid and return them best first.

    Each run's route length is divided by nearest neighbour's length on the same
    instance, so instances of different size and scale can be averaged. The
    standard error is taken over instances, because instances, not seeds, are
    the independent samples of problem difficulty.
    """
    if len(instances) == 0 or len(seeds) == 0:
        raise ValueError("Tuning needs at least one instance and one seed.")

    references = [nearest_neighbour(instance).best_cost for instance in instances]
    records = []

    for settings in settings_grid(grid):
        per_instance = []

        for instance, reference in zip(instances, references, strict=True):
            runs = [
                relative_cost(
                    algorithm(instance, replace(base_config, **settings, seed=seed)).best_cost,
                    reference,
                )
                for seed in seeds
            ]
            per_instance.append(float(np.mean(runs)))

        spread = float(np.std(per_instance, ddof=1)) if len(per_instance) > 1 else 0.0
        records.append(
            TuningRecord(
                settings=settings,
                mean_relative_cost=float(np.mean(per_instance)),
                standard_error=spread / math.sqrt(len(per_instance)),
                runs=len(instances) * len(seeds),
            )
        )

    return sorted(records, key=lambda record: record.mean_relative_cost)