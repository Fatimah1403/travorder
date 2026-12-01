"""Controlled and reproducible TravOrder experiments."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from travorder.baselines import (
    brute_force,
    nearest_neighbour,
    random_search,
)
from travorder.benchmark import (
    REPORTING_FIRST_SEED,
    relative_cost,
    reporting_instances,
)
from travorder.metrics import (
    best_cost_at_evaluation,
    generations_until_diversity_at_most,
    optimality_gap_percent,
)
from travorder.permutation_ga import permutation_ga
from travorder.problem import TspInstance
from travorder.solver import GAConfig, run_ga
from travorder.validation import require_integer


@dataclass(frozen=True)
class ExperimentRecord:
    """Measurements from one algorithm execution."""

    algorithm: str
    city_count: int
    instance_seed: int
    run_seed: int | None

    best_cost: float
    reference_cost: float
    relative_cost: float

    optimum_cost: float | None
    optimality_gap_percent: float | None

    evaluations: int
    evaluations_to_best: int
    evaluations_to_target: int | None
    target_cost: float

    runtime_seconds: float

    best_route: tuple[int, ...]
    best_cost_history: tuple[float, ...]

    diversity_history: tuple[float, ...] | None
    final_diversity: float | None
    generations_to_low_diversity: int | None

    config: GAConfig | None


def effective_budget(config: GAConfig) -> int:
    """Return evaluations affordable in complete generations."""

    return config.population_size + config.max_generations * config.offspring_per_generation


def first_evaluation_at_target(
    history: Sequence[float],
    target: float,
) -> int | None:
    """Return the first evaluation meeting a minimization target."""

    if not math.isfinite(target) or target <= 0:
        raise ValueError("Target must be finite and positive.")

    # Reuse the existing history validation.
    best_cost_at_evaluation(history, 1)

    for evaluation, cost in enumerate(history, start=1):
        if cost <= target:
            return evaluation

    return None


def _make_record(
    *,
    algorithm: str,
    instance: TspInstance,
    instance_seed: int,
    run_seed: int | None,
    result,
    reference_cost: float,
    optimum_cost: float | None,
    target_cost: float,
    config: GAConfig | None = None,
    diversity_threshold: float = 0.2,
) -> ExperimentRecord:
    """Convert different algorithm results into one common format."""

    if algorithm == "travorder":
        history = tuple(float(cost) for cost in result.evaluation_best_cost_history)
        diversity = tuple(float(value) for value in result.diversity_history)
    else:
        history = tuple(float(cost) for cost in result.best_cost_history)
        diversity = None

    best_cost_at_evaluation(history, 1)

    best_cost = float(result.best_cost)

    if history[-1] != best_cost:
        raise ValueError("Final history cost must match the reported best cost.")

    final_diversity = diversity[-1] if diversity is not None else None

    low_diversity_generation = (
        generations_until_diversity_at_most(
            diversity,
            diversity_threshold,
        )
        if diversity is not None
        else None
    )

    return ExperimentRecord(
        algorithm=algorithm,
        city_count=instance.city_count,
        instance_seed=instance_seed,
        run_seed=run_seed,
        best_cost=best_cost,
        reference_cost=reference_cost,
        relative_cost=relative_cost(
            best_cost,
            reference_cost,
        ),
        optimum_cost=optimum_cost,
        optimality_gap_percent=(
            optimality_gap_percent(best_cost, optimum_cost) if optimum_cost is not None else None
        ),
        evaluations=len(history),
        evaluations_to_best=history.index(best_cost) + 1,
        evaluations_to_target=first_evaluation_at_target(
            history,
            target_cost,
        ),
        target_cost=target_cost,
        runtime_seconds=float(result.runtime_seconds),
        best_route=tuple(int(city) for city in result.best_route),
        best_cost_history=history,
        diversity_history=diversity,
        final_diversity=final_diversity,
        generations_to_low_diversity=low_diversity_generation,
        config=config,
    )


def run_instance_experiment(
    instance: TspInstance,
    instance_seed: int,
    seeds: Sequence[int],
    travorder_config: GAConfig,
    permutation_config: GAConfig,
    *,
    exact_max_cities: int = 8,
) -> list[ExperimentRecord]:
    """Compare algorithms on one fixed problem instance."""

    require_integer(instance_seed, "Instance seed", 0)
    require_integer(exact_max_cities, "Exact city limit", 2)

    if len(seeds) == 0:
        raise ValueError("At least one algorithm seed is required.")

    for seed in seeds:
        require_integer(seed, "Algorithm seed", 0)

    if len(set(seeds)) != len(seeds):
        raise ValueError("Algorithm seeds must be distinct.")

    if not instance.has_unique_distances():
        raise ValueError("TravOrder requires unique distances.")

    # Primary experiments must use fixed-budget stopping.
    if (
        travorder_config.stagnation_limit is not None
        or permutation_config.stagnation_limit is not None
    ):
        raise ValueError("Disable stagnation stopping for budget comparisons.")

    budget = effective_budget(travorder_config)

    if budget != effective_budget(permutation_config):
        raise ValueError("Both genetic algorithms must have equal effective evaluation budgets.")

    # Compute deterministic references only once per instance.
    nearest = nearest_neighbour(instance)
    reference_cost = float(nearest.best_cost)

    exact = (
        brute_force(instance, max_cities=exact_max_cities)
        if instance.city_count <= exact_max_cities
        else None
    )

    optimum_cost = float(exact.best_cost) if exact is not None else None

    # Common target: within 1% of the optimum where known;
    # otherwise, equal or improve upon nearest neighbour.
    target_cost = optimum_cost * 1.01 if optimum_cost is not None else reference_cost

    records = [
        _make_record(
            algorithm="nearest_neighbour",
            instance=instance,
            instance_seed=instance_seed,
            run_seed=None,
            result=nearest,
            reference_cost=reference_cost,
            optimum_cost=optimum_cost,
            target_cost=target_cost,
        )
    ]

    if exact is not None:
        records.append(
            _make_record(
                algorithm="brute_force",
                instance=instance,
                instance_seed=instance_seed,
                run_seed=None,
                result=exact,
                reference_cost=reference_cost,
                optimum_cost=optimum_cost,
                target_cost=target_cost,
            )
        )

    for seed in seeds:
        proposed_config = replace(
            travorder_config,
            seed=seed,
        )

        baseline_config = replace(
            permutation_config,
            seed=seed,
        )

        # Alternate execution order to reduce systematic
        # timing effects between the genetic algorithms.
        jobs = [
            ("travorder", run_ga, proposed_config),
            (
                "permutation_ga",
                permutation_ga,
                baseline_config,
            ),
        ]

        if seed % 2:
            jobs.reverse()

        for algorithm, execute, config in jobs:
            result = execute(instance, config)

            record = _make_record(
                algorithm=algorithm,
                instance=instance,
                instance_seed=instance_seed,
                run_seed=seed,
                result=result,
                reference_cost=reference_cost,
                optimum_cost=optimum_cost,
                target_cost=target_cost,
                config=config,
            )

            if record.evaluations != budget:
                raise RuntimeError(f"{algorithm} used an unexpected budget.")

            records.append(record)

        random_result = random_search(
            instance,
            budget,
            np.random.default_rng(seed),
        )

        record = _make_record(
            algorithm="random_search",
            instance=instance,
            instance_seed=instance_seed,
            run_seed=seed,
            result=random_result,
            reference_cost=reference_cost,
            optimum_cost=optimum_cost,
            target_cost=target_cost,
        )

        if record.evaluations != budget:
            raise RuntimeError("Random search used an unexpected budget.")

        records.append(record)

    return records


def run_reporting_experiments(
    city_count: int,
    instance_count: int,
    seeds: Sequence[int],
    travorder_config: GAConfig,
    permutation_config: GAConfig,
    *,
    exact_max_cities: int = 8,
) -> list[ExperimentRecord]:
    """Run comparisons on the held-out reporting instances."""

    instances = reporting_instances(
        city_count,
        instance_count,
    )

    records = []

    for index, instance in enumerate(instances):
        records.extend(
            run_instance_experiment(
                instance=instance,
                instance_seed=REPORTING_FIRST_SEED + index,
                seeds=seeds,
                travorder_config=travorder_config,
                permutation_config=permutation_config,
                exact_max_cities=exact_max_cities,
            )
        )

    return records


def save_results(
    records: Sequence[ExperimentRecord],
    output_dir: str | Path,
) -> None:
    """Save complete JSON records and a summary CSV."""

    if len(records) == 0:
        raise ValueError("No experiment records to save.")

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    rows = [asdict(record) for record in records]

    with (directory / "raw_results.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(rows, file, indent=2, allow_nan=False)

    excluded = {
        "best_cost_history",
        "diversity_history",
        "config",
        "best_route",
    }

    summary_rows = []

    for row in rows:
        summary = {key: value for key, value in row.items() if key not in excluded}

        summary_rows.append(summary)

    with (directory / "run_summary.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(summary_rows[0]),
        )
        writer.writeheader()
        writer.writerows(summary_rows)
