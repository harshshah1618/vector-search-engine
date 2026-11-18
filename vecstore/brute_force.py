import numpy as np


def knn(data: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    """Exact k nearest neighbors by squared L2 distance. Returns indices (n_queries, k)."""
    d2 = (
        (queries ** 2).sum(1, keepdims=True)
        - 2.0 * queries @ data.T
        + (data ** 2).sum(1)[None, :]
    )
    idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(d2, idx, axis=1).argsort(axis=1)
    return np.take_along_axis(idx, order, axis=1)
