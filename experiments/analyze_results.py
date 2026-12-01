"""Analyze completed TravOrder experiment records."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from travorder.analysis import (
    compare_genetic_algorithms,
    summarize_results,
)
from travorder.experiments import ExperimentRecord
from travorder.solver import GAConfig


def load_results(path):
    """Reconstruct experiment records from saved JSON."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))

    records = []

    for row in data:
        row["best_route"] = tuple(row["best_route"])

        row["best_cost_history"] = tuple(row["best_cost_history"])

        if row["diversity_history"] is not None:
            row["diversity_history"] = tuple(row["diversity_history"])

        if row["config"] is not None:
            row["config"] = GAConfig(**row["config"])

        records.append(ExperimentRecord(**row))

    return records


def write_table(records, path):
    """Save dataclass records as CSV."""

    rows = [asdict(record) for record in records]

    if not rows:
        return

    with Path(path).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


def plot_solution_quality(summaries, output):
    """Plot normalized solution quality across problem sizes."""

    groups = defaultdict(list)

    for summary in summaries:
        if summary.algorithm != "brute_force":
            groups[summary.algorithm].append(summary)

    fig, ax = plt.subplots(figsize=(9, 5))

    for algorithm, rows in groups.items():
        rows.sort(key=lambda row: row.city_count)

        ax.errorbar(
            [row.city_count for row in rows],
            [row.mean_relative_cost for row in rows],
            yerr=[row.standard_error for row in rows],
            marker="o",
            capsize=3,
            label=algorithm,
        )

    ax.axhline(
        1.0,
        linestyle="--",
        alpha=0.5,
    )

    ax.set_xlabel("Number of cities")
    ax.set_ylabel("Cost / nearest-neighbour cost")
    ax.set_title("Solution quality across problem sizes")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output / "solution_quality.png",
        dpi=300,
    )

    plt.close(fig)


def plot_runtime(summaries, output):
    """Plot algorithm runtime as problem size increases."""

    groups = defaultdict(list)

    for summary in summaries:
        if summary.algorithm != "brute_force":
            groups[summary.algorithm].append(summary)

    fig, ax = plt.subplots(figsize=(9, 5))

    for algorithm, rows in groups.items():
        rows.sort(key=lambda row: row.city_count)

        ax.plot(
            [row.city_count for row in rows],
            [max(row.mean_runtime_seconds, 1e-12) for row in rows],
            marker="o",
            label=algorithm,
        )

    ax.set_yscale("log")
    ax.set_xlabel("Number of cities")
    ax.set_ylabel("Mean runtime in seconds (log scale)")
    ax.set_title("Computational runtime")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output / "runtime.png",
        dpi=300,
    )

    plt.close(fig)


def plot_convergence(records, output):
    """Plot mean normalized convergence for each problem size."""

    sizes = sorted({record.city_count for record in records})

    algorithms = (
        "travorder",
        "permutation_ga",
        "random_search",
    )

    for city_count in sizes:
        fig, ax = plt.subplots(figsize=(9, 5))

        for algorithm in algorithms:
            matching = [
                record
                for record in records
                if record.city_count == city_count and record.algorithm == algorithm
            ]

            if not matching:
                continue

            histories = np.asarray(
                [np.asarray(row.best_cost_history) / row.reference_cost for row in matching],
                dtype=float,
            )

            mean_history = histories.mean(axis=0)

            ax.plot(
                np.arange(1, len(mean_history) + 1),
                mean_history,
                label=algorithm,
            )

        ax.axhline(
            1.0,
            linestyle="--",
            alpha=0.5,
        )

        ax.set_xlabel("Fitness evaluations")
        ax.set_ylabel("Mean normalized best-so-far cost")

        ax.set_title(f"Convergence: {city_count} cities")

        ax.legend()
        ax.grid(alpha=0.2)

        fig.tight_layout()

        fig.savefig(
            output / f"convergence_{city_count}.png",
            dpi=300,
        )

        plt.close(fig)


def plot_diversity(records, output):
    """Plot TravOrder diversity without inventing baseline data."""

    sizes = sorted({record.city_count for record in records})

    fig, ax = plt.subplots(figsize=(9, 5))

    for city_count in sizes:
        matching = [
            record.diversity_history
            for record in records
            if record.city_count == city_count
            and record.algorithm == "travorder"
            and record.diversity_history is not None
        ]

        if not matching:
            continue

        mean_history = np.asarray(
            matching,
            dtype=float,
        ).mean(axis=0)

        ax.plot(
            np.arange(len(mean_history)),
            mean_history,
            label=f"{city_count} cities",
        )

    ax.axhline(
        0.2,
        linestyle="--",
        label="Diversity threshold",
    )

    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Proportion of unique chromosomes")
    ax.set_title("TravOrder population diversity")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output / "travorder_diversity.png",
        dpi=300,
    )

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "results_dir",
        type=Path,
    )

    args = parser.parse_args()

    if not (args.results_dir / "COMPLETED").exists():
        raise ValueError("The requested experiment is not marked complete.")

    records = load_results(args.results_dir / "raw_results.json")

    output = args.results_dir / "analysis"
    output.mkdir(exist_ok=True)

    summaries = summarize_results(records)

    comparisons = compare_genetic_algorithms(records)

    write_table(
        summaries,
        output / "algorithm_summary.csv",
    )

    write_table(
        comparisons,
        output / "paired_comparisons.csv",
    )

    plot_solution_quality(summaries, output)
    plot_runtime(summaries, output)
    plot_convergence(records, output)
    plot_diversity(records, output)

    print("\nPAIRED GENETIC ALGORITHM COMPARISONS")

    for row in comparisons:
        print(
            f"{row.city_count} cities | "
            f"mean difference={row.mean_difference:.6f} | "
            f"wins={row.wins} | "
            f"ties={row.ties} | "
            f"losses={row.losses} | "
            f"p={row.sign_test_p_value:.4f}"
        )

    print(f"\nAnalysis saved to {output}")


if __name__ == "__main__":
    main()
