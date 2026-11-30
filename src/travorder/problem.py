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
    coordinates: np.ndarray | None = None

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

        # Validate optional geographical coordinates.
        if self.coordinates is not None:
            if self.coordinates.shape != (city_count, 2):
                raise ValueError("Coordinates must contain one (x, y) pair per city.")

            if not np.isfinite(self.coordinates).all():
                raise ValueError("Coordinates must be finite.")

            offsets = self.coordinates[:, None, :] - self.coordinates[None, :, :]
            expected_distances = np.linalg.norm(offsets, axis=2)

            if not np.allclose(self.distance_matrix, expected_distances):
                raise ValueError("Distance matrix must match the supplied coordinates.")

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

    @classmethod
    def random_euclidean(
        cls,
        city_count: int,
        rng: np.random.Generator,
        *,
        max_attempts: int = 100,
    ) -> TspInstance:
        """Generate a reproducible Euclidean TSP instance.

        Cities are sampled uniformly from the unit square.
        All distinct undirected city-pair distances must be unique.
        """
        if (
            not isinstance(city_count, Integral)
            or isinstance(city_count, (bool, np.bool_))
            or city_count < 2
        ):
            raise ValueError("City count must be an integer of at least 2.")

        if (
            not isinstance(max_attempts, Integral)
            or isinstance(max_attempts, (bool, np.bool_))
            or max_attempts < 1
        ):
            raise ValueError("Maximum attempts must be a positive integer.")

        city_names = tuple(f"City {index}" for index in range(city_count))

        for _ in range(max_attempts):
            # Sample city coordinates from the unit square.
            coordinates = rng.random((city_count, 2))

            # Calculate coordinate differences for every city pair.
            offsets = coordinates[:, None, :] - coordinates[None, :, :]

            # Convert coordinate differences into Euclidean distances.
            distance_matrix = np.linalg.norm(offsets, axis=2)

            # Examine each undirected city pair exactly once.
            pair_distances = distance_matrix[np.triu_indices(city_count, k=1)]

            # Reject coincident cities.
            if np.any(pair_distances <= 0.0):
                continue

            instance = cls(
                city_names=city_names,
                distance_matrix=distance_matrix,
                coordinates=coordinates,
            )

            # Enforce unique pairwise distances.
            if instance.has_unique_distances():
                return instance

        raise RuntimeError("Unable to generate an instance with unique distances.")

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
