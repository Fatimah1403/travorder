"""Measure how much of a parent's tour survives crossover and mutation.

A genetic operator is useful when offspring keep good building blocks from their parents.
For tours the natural building block is an edge (a pair of consecutive cities). This script
compares, on random parents:

* crossover: the share of an offspring's edges that appear in at least one parent;
* mutation: the share of a parent's edges that survive in the mutated child.

TravOrder's operators act on distance-ranked genes; the permutation GA's operators act on city
sequences (order crossover and swap mutation). Parents are random, so the numbers describe the
operators themselves, not any particular stage of a run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from travorder.encoding import decode
from travorder.operators import bounded_mutation, random_chromosome, single_point_crossover
from travorder.permutation_ga import order_crossover, swap_mutation
from travorder.problem import TspInstance


def edges(route):
    """Undirected edges of a closed tour."""
    return {frozenset(pair) for pair in zip(route, [*route[1:], route[0]], strict=True)}


def shared_fraction(child, *parents):
    child_edges = edges(child)
    parent_edges = set().union(*(edges(parent) for parent in parents))
    return len(child_edges & parent_edges) / len(child_edges)


def random_tour(city_count, rng):
    return [0, *(rng.permutation(city_count - 1) + 1).tolist()]


def measure(city_count, trials, seed):
    rng = np.random.default_rng(seed)
    instance = TspInstance.random_euclidean(city_count, np.random.default_rng(city_count))

    crossover = {"travorder": [], "permutation_ga": []}
    mutation = {"travorder": [], "permutation_ga": []}

    for _ in range(trials):
        # TravOrder: chromosomes in, tours out.
        gene_a = random_chromosome(city_count, rng)
        gene_b = random_chromosome(city_count, rng)
        child_gene, _ = single_point_crossover(gene_a, gene_b, rng)
        route_a, route_b = decode(instance, gene_a), decode(instance, gene_b)
        crossover["travorder"].append(
            shared_fraction(decode(instance, child_gene), route_a, route_b)
        )

        mutated = bounded_mutation(gene_a, rng)
        mutation["travorder"].append(
            len(edges(route_a) & edges(decode(instance, mutated))) / city_count
        )

        # Permutation GA: tours are stored without the fixed start city.
        tour_a, tour_b = random_tour(city_count, rng), random_tour(city_count, rng)
        child_tour, _ = order_crossover(tour_a[1:], tour_b[1:], rng)
        crossover["permutation_ga"].append(shared_fraction([0, *child_tour], tour_a, tour_b))

        swapped = swap_mutation(tour_a[1:], rng)
        mutation["permutation_ga"].append(len(edges(tour_a) & edges([0, *swapped])) / city_count)

    return {
        "crossover_edges_from_parents": {k: float(np.mean(v)) for k, v in crossover.items()},
        "mutation_edges_kept": {k: float(np.mean(v)) for k, v in mutation.items()},
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--cities", type=int, nargs="+", default=[10, 20, 50, 100])
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/full/sensitivity/edge_inheritance.json"),
    )

    args = parser.parse_args()

    results = {}

    for city_count in args.cities:
        results[str(city_count)] = measure(city_count, args.trials, args.seed)
        print(city_count, json.dumps(results[str(city_count)]), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
