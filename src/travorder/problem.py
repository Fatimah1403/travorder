"""Problem definition for the traveling salesman problem."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True, eq=False)
class TspInstance:
    """A set of cities with a symmetric matrix of pairwise distances."""

    city_names: tuple[str, ...]
    distance_matrix: np.ndarray

    def __post_init__(self) -> None:
        # Check the matrix describes a valid set of distances
        city_count = len(self.city_names)
        if self.distance_matrix.shape != (city_count, city_count):
            raise ValueError("Distance matrix must be square, one row per city.")
        if not np.allclose(self.distance_matrix, self.distance_matrix.T):
            raise ValueError("Distance matrix must be symmetric.")
        if not np.allclose(np.diag(self.distance_matrix), 0.0):
            raise ValueError("Distance from a city to itself must be zero.")
        off_diagonal = self.distance_matrix[~np.eye(city_count, dtype=bool)]
        if np.any(off_diagonal <= 0.0):
            raise ValueError("Every distance between two different cities must be positive.")

    @property
    def city_count(self) -> int:
        return len(self.city_names)

    @classmethod
    def from_edges(cls, edges: dict[tuple[str, str], float]) -> TspInstance:
        """Build an instance from a dictionary like {("B", "L"): 3.0, ...}."""
        # Collect city names in order of first appearance
        city_names: list[str] = []
        for first_city, second_city in edges:
            for city in (first_city, second_city):
                if city not in city_names:
                    city_names.append(city)

        # Fill the symmetric distance matrix from the listed edges
        index_of_city = {name: index for index, name in enumerate(city_names)}
        distance_matrix = np.zeros((len(city_names), len(city_names)))
        for (first_city, second_city), distance in edges.items():
            first_index = index_of_city[first_city]
            second_index = index_of_city[second_city]
            distance_matrix[first_index, second_index] = distance
            distance_matrix[second_index, first_index] = distance
        return cls(tuple(city_names), distance_matrix)

    def has_unique_distances(self) -> bool:
        """Return True when no two distinct city pairs share the same distance."""
        upper_triangle = self.distance_matrix[np.triu_indices(self.city_count, k=1)]
        return len(np.unique(upper_triangle)) == len(upper_triangle)

    def validate_unique_distances(self) -> None:
        """Require distinct distances for rank-based route encoding."""
        if not self.has_unique_distances():
            raise ValueError("TravOrder requires unique distances between distinct city pairs.")

    def validate_route(self, route: Sequence[int]) -> None:
        """Validate that a route visits every city exactly once."""
        if len(route) != self.city_count:
            raise ValueError("Route must contain exactly one entry per city.")

        if any(
            not isinstance(city, Integral) or isinstance(city, (bool, np.bool_)) for city in route
        ):
            raise ValueError("Route must contain integer city indices.")

        if set(route) != set(range(self.city_count)):
            raise ValueError("Route must contain every city index exactly once.")

    def route_length(self, city_order: Sequence[int]) -> float:
        """Return the total length of a closed tour."""
        self.validate_route(city_order)

        order = np.asarray(city_order, dtype=np.intp)

        # Pair each city with its successor, including the return journey.
        next_in_route = np.roll(order, -1)

        leg_lengths = self.distance_matrix[order, next_in_route]

        return float(leg_lengths.sum())
