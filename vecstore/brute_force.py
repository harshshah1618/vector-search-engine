import numpy as np


def knn(data: np.ndarray, queries: np.ndarray, k: int, chunk: int = 256) -> np.ndarray:
    """Exact k nearest neighbors by squared L2 distance. Returns indices (n_queries, k).

    Queries are processed ``chunk`` at a time so the distance matrix stays small
    (1 GB of float32 for 256 queries against 1M vectors).
    """
    if not 1 <= k <= len(data):
        raise ValueError(f"k must be in 1..{len(data)}, got {k}")
    data_sq = (data ** 2).sum(1)[None, :]
    out = np.empty((len(queries), k), dtype=np.int64)
    for start in range(0, len(queries), chunk):
        q = queries[start : start + chunk]
        # NumPy on Apple Accelerate can raise bogus floating-point flags in matmul.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            d2 = (q ** 2).sum(1, keepdims=True) - 2.0 * q @ data.T + data_sq
        idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
        order = np.take_along_axis(d2, idx, axis=1).argsort(axis=1)
        out[start : start + chunk] = np.take_along_axis(idx, order, axis=1)
    return out
