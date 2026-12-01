"""Per-query top-k selection (plan item 4, kernel K2).

Given the distance matrix from K1, ``topk_indices`` returns the ``k`` closest
column indices of each row, sorted by ascending distance. Ties keep the
smaller index, matching a stable argsort.
"""

from pathlib import Path

import numpy as np

from gpu.l2 import cuda_available

try:
    from numba import cuda as _numba_cuda
except ImportError:  # pragma: no cover
    _numba_cuda = None

KERNEL_SOURCE = Path(__file__).with_name("topk_select.cu")
CUDA_K_MAX = 256


def topk_indices(distances, k: int, backend="auto") -> np.ndarray:
    """Indices of the ``k`` smallest entries in each row.

    Parameters
    ----------
    distances:
        float array of shape (n_queries, n_vectors).
    k:
        how many indices to keep per row. ``0`` returns shape (n_queries, 0).
    backend:
        ``"auto"``, ``"numpy"``, or ``"cuda"``. CUDA is used only when a
        device is available and ``k <= 256``.

    Returns
    -------
    int64 array of shape (n_queries, k).
    """
    distances = np.asarray(distances, dtype=np.float32)
    if distances.ndim != 2:
        raise ValueError("distances must be a rank-2 array")
    n_queries, n_vectors = distances.shape
    if k < 0 or k > n_vectors:
        raise ValueError(f"k must be in 0..{n_vectors}, got {k}")
    if k == 0 or n_queries == 0:
        return np.empty((n_queries, k), dtype=np.int64)

    chosen = _resolve_backend(backend, k)
    if chosen == "cuda":
        return _cuda_topk(distances, k)
    order = np.argsort(distances, axis=1, kind="stable")[:, :k]
    return order.astype(np.int64, copy=False)


def _resolve_backend(backend: str, k: int) -> str:
    if backend == "auto":
        if k <= CUDA_K_MAX and cuda_available():
            return "cuda"
        return "numpy"
    if backend == "numpy":
        return "numpy"
    if backend == "cuda":
        if not cuda_available():
            raise RuntimeError("CUDA backend requested but no CUDA device is available")
        if k > CUDA_K_MAX:
            raise RuntimeError(f"CUDA top-k supports k <= {CUDA_K_MAX}, got {k}")
        return "cuda"
    raise ValueError(f"unknown backend {backend!r}")


def _cuda_topk(distances: np.ndarray, k: int) -> np.ndarray:
    out = _numba_cuda.device_array((distances.shape[0], k), dtype=np.int32)
    launch_topk(_numba_cuda.to_device(distances), out, k)
    _numba_cuda.synchronize()
    return out.copy_to_host().astype(np.int64, copy=False)


def launch_topk(d_distances, d_out, k: int) -> None:
    """Run K2 on device arrays. ``d_out`` has shape (n_queries, k)."""
    threads = 128
    blocks = (d_distances.shape[0] + threads - 1) // threads
    _per_query_topk[blocks, threads](d_distances, d_out, k)


if _numba_cuda is not None:

    @_numba_cuda.jit
    def _per_query_topk(dist, out, k):
        qi = _numba_cuda.blockIdx.x * _numba_cuda.blockDim.x + _numba_cuda.threadIdx.x
        if qi >= dist.shape[0]:
            return
        n_vectors = dist.shape[1]
        best_d = _numba_cuda.local.array(CUDA_K_MAX, dtype=np.float32)
        best_i = _numba_cuda.local.array(CUDA_K_MAX, dtype=np.int32)
        for t in range(k):
            best_d[t] = np.float32(np.inf)
            best_i[t] = np.int32(-1)
        for j in range(n_vectors):
            d = dist[qi, j]
            # Most entries are no better than the current k-th: skip the scan.
            if best_i[k - 1] >= 0 and d >= best_d[k - 1]:
                continue
            pos = k
            for t in range(k):
                # Same rule as topk_select.cu: empty slots always lose, NaN
                # sorts last, and j only grows, so a strict < keeps ties stable.
                better = best_i[t] < 0 or d < best_d[t] or (best_d[t] != best_d[t] and d == d)
                if better:
                    pos = t
                    break
            if pos == k:
                continue
            for t in range(k - 1, pos, -1):
                best_d[t] = best_d[t - 1]
                best_i[t] = best_i[t - 1]
            best_d[pos] = d
            best_i[pos] = j
        for t in range(k):
            out[qi, t] = best_i[t]

else:  # pragma: no cover
    _per_query_topk = None
