"""Statistical summaries for TravOrder experiments."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from travorder.experiments import ExperimentRecord


@dataclass(frozen=True)
class AlgorithmSummary:
    """Aggregate performance for one algorithm and city count."""

    algorithm: str
    city_count: int
    runs: int
    instances: int

    mean_relative_cost: float
    standard_error: float

    mean_optimality_gap: float | None
    optimal_success_rate: float | None

    mean_runtime_seconds: float
    mean_evaluations: float

    target_success_rate: float
    mean_evaluations_to_target: float | None

    mean_final_diversity: float | None


@dataclass(frozen=True)
class PairedComparison:
    """Instance-level matched comparison of the genetic algorithms."""

    city_count: int
    instances: int

    mean_difference: float
    median_difference: float
    standard_error: float

    wins: int
    ties: int
    losses: int

    sign_test_p_value: float


def _mean(values: Sequence[float]) -> float | None:
    """Return a mean when observations are available."""

    if len(values) == 0:
        return None

    return float(np.mean(values))


def standard_error(values: Sequence[float]) -> float:
    """Estimate the standard error across independent instances."""

    if len(values) < 2:
        raise ValueError("Standard error requires at least two instances.")

    return float(np.std(values, ddof=1) / math.sqrt(len(values)))


def summarize_results(
    records: Sequence[ExperimentRecord],
) -> list[AlgorithmSummary]:
    """Aggregate records by algorithm and problem size."""

    groups = defaultdict(list)

    for record in records:
        groups[(record.city_count, record.algorithm)].append(record)

    summaries = []

    for (city_count, algorithm), rows in sorted(groups.items()):
        instances = defaultdict(list)

        for row in rows:
            instances[row.instance_seed].append(row)

        instance_means = [
            float(np.mean([row.relative_cost for row in group])) for group in instances.values()
        ]

        exact_rows = [row for row in rows if row.optimality_gap_percent is not None]

        gaps = [row.optimality_gap_percent for row in exact_rows]

        target_hits = [
            row.evaluations_to_target for row in rows if row.evaluations_to_target is not None
        ]

        diversity_values = [row.final_diversity for row in rows if row.final_diversity is not None]

        summaries.append(
            AlgorithmSummary(
                algorithm=algorithm,
                city_count=city_count,
                runs=len(rows),
                instances=len(instances),
                mean_relative_cost=float(np.mean(instance_means)),
                standard_error=(
                    standard_error(instance_means) if len(instance_means) > 1 else float("nan")
                ),
                mean_optimality_gap=_mean(gaps),
                optimal_success_rate=(
                    sum(gap <= 1e-7 for gap in gaps) / len(gaps) if gaps else None
                ),
                mean_runtime_seconds=float(np.mean([row.runtime_seconds for row in rows])),
                mean_evaluations=float(np.mean([row.evaluations for row in rows])),
                target_success_rate=(len(target_hits) / len(rows)),
                mean_evaluations_to_target=_mean(target_hits),
                mean_final_diversity=_mean(diversity_values),
            )
        )

    return summaries


def exact_sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial sign test, excluding ties."""

    if wins < 0 or losses < 0:
        raise ValueError("Counts cannot be negative.")

    total = wins + losses

    if total == 0:
        return 1.0

    smaller = min(wins, losses)

    probability = sum(math.comb(total, count) / (2**total) for count in range(smaller + 1))

    return min(1.0, 2.0 * probability)


def compare_genetic_algorithms(
    records: Sequence[ExperimentRecord],
    *,
    tolerance: float = 1e-9,
) -> list[PairedComparison]:
    """Compare matched genetic algorithm runs across instances."""

    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and non-negative.")

    pairs = defaultdict(dict)

    for record in records:
        if record.algorithm not in {
            "travorder",
            "permutation_ga",
        }:
            continue

        key = (
            record.city_count,
            record.instance_seed,
            record.run_seed,
        )

        if record.algorithm in pairs[key]:
            raise ValueError("Duplicate algorithm record for a matched run.")

        pairs[key][record.algorithm] = record

    instance_differences = defaultdict(list)

    for key, pair in pairs.items():
        if set(pair) != {
            "travorder",
            "permutation_ga",
        }:
            raise ValueError("A matched genetic algorithm run is missing.")

        city_count, instance_seed, _ = key

        proposed = pair["travorder"]
        baseline = pair["permutation_ga"]

        if proposed.evaluations != baseline.evaluations:
            raise ValueError("Matched runs have unequal evaluation budgets.")

        if proposed.reference_cost != baseline.reference_cost:
            raise ValueError("Matched runs have different reference costs.")

        difference = proposed.relative_cost - baseline.relative_cost

        instance_differences[(city_count, instance_seed)].append(difference)

    by_size = defaultdict(list)

    for (city_count, _), differences in instance_differences.items():
        by_size[city_count].append(float(np.mean(differences)))

    comparisons = []

    for city_count, differences in sorted(by_size.items()):
        wins = sum(difference < -tolerance for difference in differences)

        losses = sum(difference > tolerance for difference in differences)

        ties = len(differences) - wins - losses

        comparisons.append(
            PairedComparison(
                city_count=city_count,
                instances=len(differences),
                mean_difference=float(np.mean(differences)),
                median_difference=float(np.median(differences)),
                standard_error=(
                    standard_error(differences) if len(differences) > 1 else float("nan")
                ),
                wins=wins,
                ties=ties,
                losses=losses,
                sign_test_p_value=exact_sign_test(
                    wins,
                    losses,
                ),
            )
        )

    return comparisons
