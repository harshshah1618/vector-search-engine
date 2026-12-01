"""Exact k-NN: the distance kernel (K1) feeding the top-k kernel (K2).

On CUDA the distance matrix never leaves the device, and queries are split into
launches so that one matrix takes at most ``CUDA_SCRATCH_BYTES``.
"""

import numpy as np

from gpu.l2 import launch_l2, pairwise_squared_l2
from gpu.topk import _resolve_backend, launch_topk, topk_indices

try:
    from numba import cuda as _numba_cuda
except ImportError:  # pragma: no cover
    _numba_cuda = None

CUDA_SCRATCH_BYTES = 256 << 20


class ExactSearcher:
    """Brute-force search over fixed vectors, which are uploaded only once."""

    def __init__(self, data, backend="auto"):
        self.data = np.ascontiguousarray(np.asarray(data, dtype=np.float32))
        if self.data.ndim != 2:
            raise ValueError("data must be a rank-2 array")
        self.backend = backend
        self._d_data = None

    def search_batch(self, queries, k: int) -> np.ndarray:
        """Ids of the ``k`` closest vectors, shape (n_queries, k), closest first.
        Ties keep the smaller id."""
        n_vectors, dim = self.data.shape
        queries = np.ascontiguousarray(np.asarray(queries, dtype=np.float32)).reshape(-1, dim)
        if k < 0 or k > n_vectors:
            raise ValueError(f"k must be in 0..{n_vectors}, got {k}")
        chosen = _resolve_backend(self.backend, k)
        out = np.empty((len(queries), k), dtype=np.int64)
        if k == 0:
            return out
        if chosen == "cuda" and self._d_data is None:
            self._d_data = _numba_cuda.to_device(self.data)
        chunk = max(1, CUDA_SCRATCH_BYTES // (4 * n_vectors))
        for start in range(0, len(queries), chunk):
            q = queries[start : start + chunk]
            if chosen == "cuda":
                found = self._cuda_chunk(q, k)
            else:
                found = topk_indices(pairwise_squared_l2(q, self.data, "numpy"), k, "numpy")
            out[start : start + chunk] = found
        return out

    def _cuda_chunk(self, queries, k: int) -> np.ndarray:
        d_dist = _numba_cuda.device_array((len(queries), len(self.data)), dtype=np.float32)
        d_out = _numba_cuda.device_array((len(queries), k), dtype=np.int32)
        launch_l2(_numba_cuda.to_device(queries), self._d_data, d_dist)
        launch_topk(d_dist, d_out, k)
        return d_out.copy_to_host()
