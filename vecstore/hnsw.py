import numpy as np


class HNSW:
    """Hierarchical Navigable Small World index (to be implemented)."""

    def __init__(self, dim: int, M: int = 16, ef_construction: int = 100, seed: int = 0):
        self.dim = dim
        self.M = M
        self.ef_construction = ef_construction
        self.rng = np.random.default_rng(seed)

    def add(self, vectors: np.ndarray) -> None:
        raise NotImplementedError

    def search(self, query: np.ndarray, k: int, ef: int = 50) -> np.ndarray:
        raise NotImplementedError
