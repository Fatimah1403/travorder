"""Tests for TSP problem construction and route evaluation."""

import numpy as np
import pytest

from travorder.problem import TspInstance

EXAMPLE_EDGES = {
    ("B", "L"): 3.0,
    ("L", "M"): 4.5,
    ("M", "S"): 3.1,
    ("S", "L"): 5.7,
    ("B", "M"): 7.6,
    ("B", "S"): 7.8,
}


@pytest.fixture
def example_instance():
    return TspInstance.from_edges(EXAMPLE_EDGES)


def test_city_names_follow_order_of_first_appearance(example_instance):
    assert example_instance.city_names == ("B", "L", "M", "S")


def test_distance_matrix_is_symmetric(example_instance):
    matrix = example_instance.distance_matrix
    assert (matrix == matrix.T).all()


def test_example_distances_are_unique(example_instance):
    assert example_instance.has_unique_distances()


def test_repeated_distance_is_detected():
    edges = {("A", "B"): 1.0, ("B", "C"): 1.0, ("A", "C"): 2.0}
    assert not TspInstance.from_edges(edges).has_unique_distances()


def test_missing_distance_is_rejected():
    edges = {("A", "B"): 1.0, ("B", "C"): 2.0}
    with pytest.raises(ValueError):
        TspInstance.from_edges(edges)


def test_route_length_of_the_shortest_tour(example_instance):
    assert example_instance.route_length([0, 1, 2, 3]) == pytest.approx(18.4)


def test_route_length_is_the_same_in_both_directions(example_instance):
    forward = example_instance.route_length([0, 1, 2, 3])
    backward = example_instance.route_length([0, 3, 2, 1])
    assert forward == pytest.approx(backward)


def test_route_length_of_a_long_tour(example_instance):
    assert example_instance.route_length([0, 2, 1, 3]) == pytest.approx(25.6)


def test_route_with_a_repeated_city_is_rejected(example_instance):
    with pytest.raises(ValueError):
        example_instance.route_length([0, 1, 1, 3])


def test_route_with_a_missing_city_is_rejected(example_instance):
    with pytest.raises(ValueError):
        example_instance.route_length([0, 1, 2])


def test_city_count(example_instance):
    assert example_instance.city_count == 4


def test_distance_matrix_values(example_instance):
    expected = np.array(
        [
            [0.0, 3.0, 7.6, 7.8],
            [3.0, 0.0, 4.5, 5.7],
            [7.6, 4.5, 0.0, 3.1],
            [7.8, 5.7, 3.1, 0.0],
        ]
    )

    np.testing.assert_allclose(
        example_instance.distance_matrix,
        expected,
    )


def test_remaining_distinct_tour(example_instance):
    assert example_instance.route_length([0, 1, 3, 2]) == pytest.approx(19.4)


def test_rotated_route_preserves_length(example_instance):
    original = example_instance.route_length([0, 1, 2, 3])
    rotated = example_instance.route_length([2, 3, 0, 1])

    assert original == pytest.approx(rotated)


def test_numpy_integer_indices_are_supported(example_instance):
    route = np.array([0, 1, 2, 3], dtype=np.int64)

    assert example_instance.route_length(route) == pytest.approx(18.4)


@pytest.mark.parametrize(
    "route",
    [
        pytest.param([0.0, 1, 2, 3], id="float-index"),
        pytest.param([False, True, 2, 3], id="boolean-index"),
        pytest.param([np.bool_(False), 1, 2, 3], id="numpy-boolean"),
        pytest.param([0, 1, 2, -1], id="negative-index"),
        pytest.param([0, 1, 2, 4], id="out-of-range"),
        pytest.param([0, 1, 2, 3, 0], id="repeated-start"),
        pytest.param([], id="empty-route"),
        pytest.param(["0", 1, 2, 3], id="string-index"),
    ],
)
def test_invalid_route_indices_are_rejected(example_instance, route):
    with pytest.raises(ValueError):
        example_instance.route_length(route)


def test_unique_distance_constraint_accepts_valid_instance(example_instance):
    example_instance.validate_unique_distances()


def test_unique_distance_constraint_rejects_ties():
    edges = {
        ("A", "B"): 1.0,
        ("A", "C"): 1.0,
        ("B", "C"): 2.0,
    }

    instance = TspInstance.from_edges(edges)

    with pytest.raises(ValueError, match="unique distances"):
        instance.validate_unique_distances()


def test_asymmetric_matrix_is_rejected():
    matrix = np.array(
        [
            [0.0, 2.0],
            [3.0, 0.0],
        ]
    )

    with pytest.raises(ValueError, match="symmetric"):
        TspInstance(("A", "B"), matrix)


def test_nonzero_diagonal_is_rejected():
    matrix = np.array(
        [
            [1.0, 2.0],
            [2.0, 0.0],
        ]
    )

    with pytest.raises(ValueError, match="zero"):
        TspInstance(("A", "B"), matrix)


def test_negative_distance_is_rejected():
    matrix = np.array(
        [
            [0.0, -2.0],
            [-2.0, 0.0],
        ]
    )

    with pytest.raises(ValueError, match="positive"):
        TspInstance(("A", "B"), matrix)


def test_invalid_matrix_shape_is_rejected():
    with pytest.raises(ValueError, match="square"):
        TspInstance(("A", "B"), np.zeros((2, 3)))
