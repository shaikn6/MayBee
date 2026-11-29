import networkx as nx
import numpy as np

STRUCTURAL_DIMENSIONS = 4


def structural_embeddings(graph):
    users = sorted(graph)
    if not users:
        return {}
    adjacency = nx.to_numpy_array(graph, nodelist=users, weight="depth")
    eigenvalues = np.linalg.eigvalsh(adjacency)
    spectral_radius = np.max(np.abs(eigenvalues)) or 1
    scaled = adjacency / spectral_radius
    # Diagonals of the powers capture weighted return walks.
    vectors = np.stack([np.diag(np.linalg.matrix_power(scaled, k))
                        for k in range(2, 2 + STRUCTURAL_DIMENSIONS)], axis=1)
    return dict(zip(users, vectors))


def structural_similarity(embeddings, a, b):
    first, second = embeddings[a], embeddings[b]
    if not first.any() or not second.any():
        return 0.0
    return 1 / (1 + np.linalg.norm(first - second))
