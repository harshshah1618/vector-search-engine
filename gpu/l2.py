"""Batched squared-L2 distance (plan item 4, kernel K1).

`pairwise_squared_l2` is the distance primitive the later GPU search kernels
will call. The CUDA kernel lives in ``l2_distance.cu``; this module runs the
same loop through Numba when a CUDA device is present, and a NumPy loop
otherwise. Both paths accumulate in float32 the way ``HNSW._dist`` does.
"""

from pathlib import Path

import numpy as np

try:
    from numba import config as _numba_config
    from numba import cuda as _numba_cuda
except ImportError:  # pragma: no cover - numba is optional for the CUDA path
    _numba_config = _numba_cuda = None

KERNEL_SOURCE = Path(__file__).with_name("l2_distance.cu")
# True under NUMBA_ENABLE_CUDASIM=1, where kernels run in Python on the CPU.
# Results are meaningful there, timings are not.
CUDA_SIMULATED = bool(_numba_config is not None and _numba_config.ENABLE_CUDASIM)


def pairwise_squared_l2(queries, data, backend="auto") -> np.ndarray:
    """Squared L2 between every query row and every data row.

    Parameters
    ----------
    queries, data:
        float arrays of shape (n_queries, dim) and (n_vectors, dim).
    backend:
        ``"auto"`` uses CUDA when a device is available, otherwise NumPy.
        ``"numpy"`` and ``"cuda"`` force one path.

    Returns
    -------
    float32 array of shape (n_queries, n_vectors).
    """
    queries = np.asarray(queries, dtype=np.float32)
    data = np.asarray(data, dtype=np.float32)
    if queries.ndim != 2 or data.ndim != 2:
        raise ValueError("queries and data must be rank-2 arrays")
    if queries.shape[1] != data.shape[1]:
        raise ValueError(
            f"dim mismatch: queries {queries.shape[1]} vs data {data.shape[1]}"
        )

    chosen = _resolve_backend(backend)
    n_queries, n_vectors = queries.shape[0], data.shape[0]
    if n_queries == 0 or n_vectors == 0:
        return np.empty((n_queries, n_vectors), dtype=np.float32)
    if chosen == "cuda":
        return _cuda_l2(queries, data)
    return _numpy_l2(queries, data)


def cuda_available() -> bool:
    if _numba_cuda is None:
        return False
    try:
        return bool(_numba_cuda.is_available())
    except Exception:
        return False


def _resolve_backend(backend: str) -> str:
    if backend == "auto":
        return "cuda" if cuda_available() else "numpy"
    if backend == "numpy":
        return "numpy"
    if backend == "cuda":
        if not cuda_available():
            raise RuntimeError("CUDA backend requested but no CUDA device is available")
        return "cuda"
    raise ValueError(f"unknown backend {backend!r}")


def _numpy_l2(queries: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Same sum-of-squares reduction as ``HNSW._dist`` for one query."""
    rows = []
    for q in queries:
        diff = data - q
        rows.append(np.einsum("ij,ij->i", diff, diff))
    return np.stack(rows).astype(np.float32, copy=False)


def _cuda_l2(queries: np.ndarray, data: np.ndarray) -> np.ndarray:
    n_queries = queries.shape[0]
    n_vectors = data.shape[0]
    out = _numba_cuda.device_array((n_queries, n_vectors), dtype=np.float32)
    launch_l2(_numba_cuda.to_device(queries), _numba_cuda.to_device(data), out)
    _numba_cuda.synchronize()
    return out.copy_to_host()


def launch_l2(d_queries, d_data, d_out) -> None:
    """Run K1 on device arrays. ``d_out`` has shape (n_queries, n_vectors)."""
    n_queries, n_vectors = d_out.shape
    threads = (16, 16)
    blocks = (
        (n_vectors + threads[0] - 1) // threads[0],
        (n_queries + threads[1] - 1) // threads[1],
    )
    _batched_squared_l2[blocks, threads](d_queries, d_data, d_out)


if _numba_cuda is not None:

    @_numba_cuda.jit
    def _batched_squared_l2(queries, data, out):
        # Same indexing and fma loop as batched_squared_l2 in l2_distance.cu.
        ni = _numba_cuda.blockIdx.x * _numba_cuda.blockDim.x + _numba_cuda.threadIdx.x
        qi = _numba_cuda.blockIdx.y * _numba_cuda.blockDim.y + _numba_cuda.threadIdx.y
        n_queries = queries.shape[0]
        n_vectors = data.shape[0]
        dim = queries.shape[1]
        if qi >= n_queries or ni >= n_vectors:
            return
        acc = np.float32(0.0)
        for d in range(dim):
            diff = queries[qi, d] - data[ni, d]
            acc += diff * diff
        out[qi, ni] = acc

else:  # pragma: no cover
    _batched_squared_l2 = None
