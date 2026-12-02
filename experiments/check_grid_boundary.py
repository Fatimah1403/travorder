"""Check whether TravOrder's selected mutation rate sits at the edge of the tuning grid.

The full experiment tuned the mutation rate over {0.1, 0.2, 0.4} and TravOrder chose 0.4 at every
size from 8 cities up. A value at the edge of a grid may mean the true optimum lies beyond it.
This script re-tunes only the mutation rate over a wider range, holding the other selected
settings fixed. It uses the *tuning* instances only; the held-out reporting instances are untouched.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from travorder.benchmark import tune, tuning_instances
from travorder.solver import GAConfig, run_ga

# Crossover rate and tournament size selected for TravOrder in the full experiment.
SELECTED = {
    8: (0.7, 2),
    10: (0.7, 2),
    20: (0.9, 3),
    50: (0.9, 2),
    100: (0.9, 2),
}

TUNING_SEEDS = [1000, 1001, 1002]
TUNING_INSTANCE_COUNT = 5


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--cities", type=int, nargs="+", default=[20, 50, 100])
    parser.add_argument("--mutation-rates", type=float, nargs="+", default=[0.4, 0.7, 1.0])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/full/sensitivity/mutation_boundary.json"),
    )

    args = parser.parse_args()

    results = {}

    for city_count in args.cities:
        crossover_rate, tournament_size = SELECTED[city_count]

        base_config = replace(
            GAConfig(),
            crossover_rate=crossover_rate,
            tournament_size=tournament_size,
        )

        print(f"Re-tuning mutation rate: {city_count} cities", flush=True)

        records = tune(
            run_ga,
            tuning_instances(city_count, TUNING_INSTANCE_COUNT),
            base_config,
            {"mutation_rate": args.mutation_rates},
            TUNING_SEEDS,
        )

        results[str(city_count)] = [
            {
                "settings": dict(record.settings),
                "mean": record.mean_relative_cost,
                "se": record.standard_error,
                "runs": record.runs,
            }
            for record in records
        ]

        for record in records:
            print(
                f"  mutation={record.settings['mutation_rate']}: "
                f"{record.mean_relative_cost:.4f} +/- {record.standard_error:.4f}",
                flush=True,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
