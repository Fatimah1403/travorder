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
