import networkx as nx
import numpy as np
import pytest

from app.services.structural import STRUCTURAL_DIMENSIONS, structural_embeddings


@pytest.mark.parametrize("size", range(1, 6))
def test_structural_embeddings_shape_and_determinism(size):
    graph = nx.path_graph(size)
    first = structural_embeddings(graph)
    second = structural_embeddings(graph)
    assert set(first) == set(graph)
    for user, vector in first.items():
        assert vector.shape == (STRUCTURAL_DIMENSIONS,)
        assert np.isfinite(vector).all()
        np.testing.assert_array_equal(vector, second[user])


def test_similar_graph_roles_are_closer():
    vectors = structural_embeddings(nx.star_graph(4))
    assert np.linalg.norm(vectors[1] - vectors[2]) < np.linalg.norm(vectors[1] - vectors[0])
