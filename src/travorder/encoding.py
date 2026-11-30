"""Distance-ranked chromosome encoding for the traveling salesman problem.

A chromosome lists, for each step of a tour, the rank of the next city
among the cities not yet visited, ordered by distance from the current
city (1 = closest, 2 = second closest, and so on).
"""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral

import numpy as np

from travorder.problem import TspInstance


def gene_upper_bounds(city_count: int) -> np.ndarray:
    """Return the largest allowed rank for each gene position."""
    if (
        not isinstance(city_count, Integral)
        or isinstance(city_count, (bool, np.bool_))
        or city_count < 2
    ):
        raise ValueError("City count must be an integer of at least two.")

    return np.arange(city_count - 1, 0, -1)


def validate_chromosome(
    chromosome: Sequence[int],
    city_count: int,
) -> None:
    """Reject chromosomes containing invalid gene values."""
    upper_bounds = gene_upper_bounds(city_count)

    if len(chromosome) != len(upper_bounds):
        raise ValueError(f"A chromosome for {city_count} cities needs {len(upper_bounds)} genes.")

    for position, (gene, upper_bound) in enumerate(
        zip(chromosome, upper_bounds, strict=True),
        start=1,
    ):
        if not isinstance(gene, Integral) or isinstance(gene, (bool, np.bool_)):
            raise ValueError(f"Gene {position} must be an integer.")

        if not 1 <= gene <= upper_bound:
            raise ValueError(f"Gene {position} must be between 1 and {upper_bound}, got {gene}.")


def _validate_encoding_instance(
    instance: TspInstance,
    start_city: int,
) -> None:
    """Validate prerequisites for distance-ranked encoding."""
    gene_upper_bounds(instance.city_count)

    if (
        not isinstance(start_city, Integral)
        or isinstance(start_city, (bool, np.bool_))
        or not 0 <= start_city < instance.city_count
    ):
        raise ValueError("Invalid starting city index.")

    if not instance.has_unique_distances():
        raise ValueError("Distance-ranked encoding requires unique distances.")


def _rank_unvisited(
    instance: TspInstance,
    current_city: int,
    unvisited: set[int],
) -> list[int]:
    """Order unvisited cities by distance from the current city."""
    return sorted(
        unvisited,
        key=lambda city: instance.distance_matrix[current_city, city],
    )


def decode(
    instance: TspInstance,
    chromosome: Sequence[int],
    start_city: int = 0,
) -> list[int]:
    """Convert a distance-ranked chromosome into a valid city route."""
    _validate_encoding_instance(instance, start_city)
    validate_chromosome(chromosome, instance.city_count)

    route = [int(start_city)]
    unvisited = set(range(instance.city_count))
    unvisited.remove(start_city)

    for gene in chromosome:
        current_city = route[-1]

        ranked_cities = _rank_unvisited(instance, current_city, unvisited)

        next_city = ranked_cities[gene - 1]

        route.append(next_city)
        unvisited.remove(next_city)

    return route


def encode(
    instance: TspInstance,
    route: Sequence[int],
    start_city: int = 0,
) -> list[int]:
    """Convert a valid city route into a distance-ranked chromosome."""
    _validate_encoding_instance(instance, start_city)
    instance.validate_route(route)

    if route[0] != start_city:
        raise ValueError("Route must begin at the specified starting city.")

    chromosome = []
    unvisited = set(range(instance.city_count))
    unvisited.remove(start_city)

    for current_city, next_city in zip(route[:-1], route[1:], strict=True):
        ranked_cities = _rank_unvisited(instance, current_city, unvisited)

        rank = ranked_cities.index(next_city) + 1

        chromosome.append(rank)
        unvisited.remove(next_city)

    return chromosome
