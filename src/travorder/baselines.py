"""Baseline algorithms that TravOrder is compared against."""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from travorder.problem import TspInstance
from travorder.validation import require_finite, require_integer

START_CITY = 0


@dataclass(frozen=True)
class BaselineResult:
    """Outcome of one baseline run.

    Every baseline starts its routes at city 0 and evaluates them
    using TspInstance.route_length.

    One fitness evaluation represents one complete route-length
    calculation. History records the best cost after each evaluation.
    """

    method: str
    best_route: tuple[int, ...]
    best_cost: float
    runtime_seconds: float
    best_cost_history: tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.method, str) or not self.method.strip():
            raise ValueError("Method must be a non-empty string.")

        if not self.best_cost_history:
            raise ValueError("History must contain at least one evaluation.")

        # Validate recorded fitness values.
        for cost in self.best_cost_history:
            require_finite(cost, "History cost")

            if cost <= 0:
                raise ValueError("History costs must be positive.")

        # Best-so-far fitness must never become worse.
        if any(later > earlier for earlier, later in itertools.pairwise(self.best_cost_history)):
            raise ValueError("Best-so-far history cannot increase.")

        require_finite(self.best_cost, "Best cost")

        if self.best_cost != self.best_cost_history[-1]:
            raise ValueError("Best cost must match the end of the history.")

        # Validate execution time.
        require_finite(self.runtime_seconds, "Runtime")

        if self.runtime_seconds < 0:
            raise ValueError("Runtime cannot be negative.")

        # Validate the route representation.
        if len(self.best_route) < 2:
            raise ValueError("A route must contain at least two cities.")

        for city in self.best_route:
            require_integer(city, "City index", 0)

        if self.best_route[0] != START_CITY:
            raise ValueError(f"Route must start at city {START_CITY}.")

        if set(self.best_route) != set(range(len(self.best_route))):
            raise ValueError("Route must contain every city index exactly once.")

    @property
    def evaluations(self) -> int:
        """Return the number of complete route-length calculations."""
        return len(self.best_cost_history)

    @property
    def evaluations_to_best(self) -> int:
        """Return the evaluation that first reached the final best cost."""
        return next(
            count
            for count, cost in enumerate(self.best_cost_history, start=1)
            if cost == self.best_cost
        )


class _BestSoFar:
    """Track the best evaluated route and its convergence history."""

    def __init__(self) -> None:
        self.route: tuple[int, ...] = ()
        self.cost = math.inf
        self.history: list[float] = []

    def record(self, route: Sequence[int], cost: float) -> None:
        """Record one evaluated route."""

        if cost < self.cost:
            self.route = tuple(int(city) for city in route)
            self.cost = float(cost)

        self.history.append(self.cost)

    def result(
        self,
        method: str,
        start_time: float,
    ) -> BaselineResult:
        """Package the recorded search results."""

        return BaselineResult(
            method=method,
            best_route=self.route,
            best_cost=self.cost,
            runtime_seconds=time.perf_counter() - start_time,
            best_cost_history=tuple(self.history),
        )


def nearest_neighbour(instance: TspInstance) -> BaselineResult:
    """Construct a route by repeatedly choosing the nearest unvisited city."""

    require_integer(instance.city_count, "City count", 2)

    start_time = time.perf_counter()

    route = [START_CITY]
    unvisited = list(range(1, instance.city_count))

    while unvisited:
        current_city = route[-1]

        distances = instance.distance_matrix[current_city]

        closest = min(
            unvisited,
            key=lambda city: distances[city],
        )

        route.append(closest)
        unvisited.remove(closest)

    best = _BestSoFar()
    best.record(route, instance.route_length(route))

    return best.result("nearest_neighbour", start_time)


def random_search(
    instance: TspInstance,
    max_evaluations: int,
    rng: np.random.Generator,
) -> BaselineResult:
    """Evaluate uniformly sampled random routes and retain the best."""

    require_integer(instance.city_count, "City count", 2)
    require_integer(max_evaluations, "Evaluation budget", 1)

    start_time = time.perf_counter()
    best = _BestSoFar()

    for _ in range(max_evaluations):
        shuffled = rng.permutation(instance.city_count - 1) + 1

        route = [START_CITY, *shuffled.tolist()]

        best.record(route, instance.route_length(route))

    return best.result("random_search", start_time)


def brute_force(
    instance: TspInstance,
    max_cities: int = 10,
) -> BaselineResult:
    """Find an optimal tour by exhaustive search on a symmetric TSP."""

    require_integer(max_cities, "Maximum city count", 2)
    require_integer(instance.city_count, "City count", 2)

    if instance.city_count > max_cities:
        raise ValueError(
            f"Brute force is limited to {max_cities} cities; "
            f"this instance has {instance.city_count}."
        )

    start_time = time.perf_counter()
    best = _BestSoFar()

    for order in itertools.permutations(range(1, instance.city_count)):
        # Remove reversed duplicates for symmetric tours.
        # For two cities, there is only one possible ordering.
        if len(order) > 1 and order[0] > order[-1]:
            continue

        route = (START_CITY, *order)

        best.record(route, instance.route_length(route))

    return best.result("brute_force", start_time)
