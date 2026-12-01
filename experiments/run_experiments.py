"""Tune and evaluate TravOrder against its baselines."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from travorder.benchmark import tune, tuning_instances

from travorder.experiments import (
    effective_budget,
    run_reporting_experiments,
    save_results,
)
from travorder.permutation_ga import permutation_ga
from travorder.solver import GAConfig, run_ga

TUNING_GRID = {
    "crossover_rate": [0.7, 0.9],
    "mutation_rate": [0.1, 0.2, 0.4],
    "tournament_size": [2, 3],
}


def experiment_settings(mode):
    """Return the predeclared experimental configuration."""

    if mode == "smoke":
        return (
            [5, 8],
            2,
            2,
            2,
            1,
            GAConfig(
                population_size=6,
                max_evaluations=30,
                tournament_size=2,
                elite_count=1,
            ),
            {"mutation_rate": [0.1, 0.4]},
        )

    if mode == "pilot":
        return (
            [6, 8, 20],
            3,
            5,
            3,
            2,
            GAConfig(
                population_size=20,
                max_evaluations=500,
                elite_count=2,
            ),
            TUNING_GRID,
        )

    if mode == "full":
        return (
            [6, 8, 10, 20, 50, 100],
            10,
            30,
            5,
            3,
            GAConfig(),
            TUNING_GRID,
        )

    raise ValueError("Unknown experiment mode.")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["smoke", "pilot", "full"],
        default="smoke",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    output = args.output or Path("results") / args.mode

    # Protect completed or partially completed experiments.
    output.mkdir(parents=True, exist_ok=False)

    (
        sizes,
        instance_count,
        run_count,
        tuning_count,
        tuning_run_count,
        base_config,
        grid,
    ) = experiment_settings(args.mode)

    manifest = {
        "mode": args.mode,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "city_counts": sizes,
        "reporting_instances": instance_count,
        "reporting_seeds": list(range(run_count)),
        "tuning_instances": tuning_count,
        "tuning_seeds": list(range(1000, 1000 + tuning_run_count)),
        "base_config": asdict(base_config),
        "effective_budget": effective_budget(base_config),
        "tuning_grid": grid,
        "exact_max_cities": 8,
    }

    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    all_records = []

    for city_count in sizes:
        print(
            f"\nTuning both algorithms: {city_count} cities",
            flush=True,
        )

        instances = tuning_instances(
            city_count,
            tuning_count,
        )

        tuning_seeds = manifest["tuning_seeds"]

        proposed_tuning = tune(
            run_ga,
            instances,
            base_config,
            grid,
            tuning_seeds,
        )

        baseline_tuning = tune(
            permutation_ga,
            instances,
            base_config,
            grid,
            tuning_seeds,
        )

        proposed_config = replace(
            base_config,
            **proposed_tuning[0].settings,
        )

        baseline_config = replace(
            base_config,
            **baseline_tuning[0].settings,
        )

        size_output = output / f"cities_{city_count}"
        size_output.mkdir()

        tuning_data = {
            "travorder": [asdict(record) for record in proposed_tuning],
            "permutation_ga": [asdict(record) for record in baseline_tuning],
            "selected_travorder": asdict(proposed_config),
            "selected_permutation": asdict(baseline_config),
        }

        (size_output / "tuning.json").write_text(
            json.dumps(tuning_data, indent=2),
            encoding="utf-8",
        )

        print(
            "Selected TravOrder:",
            proposed_tuning[0].settings,
            flush=True,
        )

        print(
            "Selected permutation GA:",
            baseline_tuning[0].settings,
            flush=True,
        )

        print(
            "Running held-out reporting instances...",
            flush=True,
        )

        records = run_reporting_experiments(
            city_count=city_count,
            instance_count=instance_count,
            seeds=list(range(run_count)),
            travorder_config=proposed_config,
            permutation_config=baseline_config,
        )

        save_results(records, size_output)

        all_records.extend(records)

        print(
            f"Completed {city_count} cities: {len(records)} records.",
            flush=True,
        )

    save_results(all_records, output)

    (output / "COMPLETED").touch()

    print(f"\nExperiment completed: {output}")
    print(f"Total result records: {len(all_records)}")


if __name__ == "__main__":
    main()
