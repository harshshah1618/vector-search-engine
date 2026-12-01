"""Batched layer-0 HNSW beam search (plan item 4, kernel K3).

Upper layers are a single greedy hop, so they stay in ``HNSW._search_layer``.
The base layer is the expensive one: ``search_batch`` runs it for every query
with the same beam loop as the CPU index. The CUDA kernel is
``layer0_search.cu``; the NumPy path is what the tests check against
``HNSW.search_batch``.
"""

from pathlib import Path

import numpy as np

from gpu.heap import heappop, heappush
from gpu.l2 import cuda_available
from gpu.topk import CUDA_K_MAX

try:
    from numba import cuda as _numba_cuda
except ImportError:  # pragma: no cover
    _numba_cuda = None

KERNEL_SOURCE = Path(__file__).with_name("layer0_search.cu")
# Upper bound on per-launch scratch (visited flags, candidate heaps, beams).
# Larger query batches are split into several launches.
CUDA_SCRATCH_BYTES = 256 << 20


def layer0_csr(index):
    """CSR of ``index.graph[0]``. Offsets are length n+1, neighbors are int32."""
    n = len(index)
    adj = index.graph[0] if index.graph else {}
    offsets = np.zeros(n + 1, dtype=np.int32)
    for node, nbrs in adj.items():
        offsets[node + 1] = len(nbrs)
    np.cumsum(offsets, out=offsets)
    neighbors = np.empty(int(offsets[-1]), dtype=np.int32)
    for node, nbrs in adj.items():
        start = int(offsets[node])
        neighbors[start : start + len(nbrs)] = nbrs
    return offsets, neighbors


def search_layer0(data, offsets, neighbors, queries, entries, ef: int, backend="auto") -> np.ndarray:
    """Layer-0 beam search from one entry id per query.

    Returns int64 ids of shape (n_queries, ef), closest first. Columns that
    the beam never filled are -1.
    """
    data = np.asarray(data, dtype=np.float32)
    queries = np.asarray(queries, dtype=np.float32)
    offsets = np.asarray(offsets, dtype=np.int32)
    neighbors = np.asarray(neighbors, dtype=np.int32)
    entries = np.asarray(entries, dtype=np.int32).reshape(-1)
    if queries.ndim != 2 or data.ndim != 2:
        raise ValueError("queries and data must be rank-2 arrays")
    if queries.shape[1] != data.shape[1]:
        raise ValueError("dim mismatch between queries and data")
    if offsets.shape != (data.shape[0] + 1,):
        raise ValueError("offsets must have length n_vectors + 1")
    if entries.shape[0] != queries.shape[0]:
        raise ValueError("one entry id is required per query")
    if ef < 1:
        raise ValueError("ef must be >= 1")

    n_queries = queries.shape[0]
    if n_queries == 0:
        return np.empty((0, ef), dtype=np.int64)

    chosen = _resolve_backend(backend, ef)
    if chosen == "cuda":
        found = _cuda_layer0(data, offsets, neighbors, queries, entries, ef)
    else:
        found = np.stack([
            _search_one(queries[qi], data, offsets, neighbors, int(entries[qi]), ef)
            for qi in range(n_queries)
        ])
    return found.astype(np.int64, copy=False)


def search_batch(index, queries, k: int, ef: int = 50, backend="auto") -> np.ndarray:
    """Approximate k-NN for each query.

    Greedy descent through layers above 0 uses the CPU index. Layer 0 uses
    ``search_layer0``. ``ef`` is raised to at least ``k``, matching
    ``HNSW.search``.
    """
    queries = np.asarray(queries, dtype=np.float32).reshape(-1, index.dim)
    if k < 0:
        raise ValueError("k must be >= 0")
    if k == 0 or index.entry is None or len(queries) == 0:
        return np.empty((len(queries), 0), dtype=np.int64)
    ef_search = max(int(ef), int(k))
    offsets, neighbors = layer0_csr(index)
    entries = np.empty(len(queries), dtype=np.int32)
    for qi, q in enumerate(queries):
        ep = [index.entry]
        for level in range(index.max_level, 0, -1):
            ep = [index._search_layer(q, ep, 1, level)[0][1]]
        entries[qi] = ep[0]
    found = search_layer0(
        index.data, offsets, neighbors, queries, entries, ef_search, backend=backend
    )
    return found[:, :k]


def _resolve_backend(backend: str, ef: int) -> str:
    if backend == "auto":
        if ef <= CUDA_K_MAX and cuda_available():
            return "cuda"
        return "numpy"
    if backend == "numpy":
        return "numpy"
    if backend == "cuda":
        if not cuda_available():
            raise RuntimeError("CUDA backend requested but no CUDA device is available")
        if ef > CUDA_K_MAX:
            raise RuntimeError(f"CUDA layer-0 search supports ef <= {CUDA_K_MAX}, got {ef}")
        return "cuda"
    raise ValueError(f"unknown backend {backend!r}")


def _row_dists(data: np.ndarray, q: np.ndarray, ids) -> np.ndarray:
    diff = data[ids] - q
    return np.einsum("ij,ij->i", diff, diff)


def _search_one(q, data, offsets, neighbors, entry: int, ef: int) -> np.ndarray:
    visited = {entry}
    d0 = _row_dists(data, q, [entry])[0]
    cand_d, cand_i = [], []
    best_d, best_i = [], []
    heappush(cand_d, cand_i, d0, entry, False)
    heappush(best_d, best_i, d0, entry, True)

    while cand_d:
        d, c = heappop(cand_d, cand_i, False)
        if d > best_d[0]:
            break
        nbrs = []
        for nbr in neighbors[int(offsets[c]) : int(offsets[c + 1])]:
            nbr = int(nbr)
            if nbr not in visited:
                visited.add(nbr)
                nbrs.append(nbr)
        if not nbrs:
            continue
        dists = _row_dists(data, q, nbrs)
        for dn, nbr in zip(dists, nbrs):
            if len(best_d) < ef or dn < best_d[0]:
                heappush(cand_d, cand_i, dn, nbr, False)
                heappush(best_d, best_i, dn, nbr, True)
                if len(best_d) > ef:
                    heappop(best_d, best_i, True)

    order = sorted(range(len(best_d)), key=lambda t: (best_d[t], best_i[t]))
    out = np.full(ef, -1, dtype=np.int64)
    for slot, t in enumerate(order):
        if slot == ef:
            break
        out[slot] = best_i[t]
    return out


def _queries_per_launch(n_vectors: int) -> int:
    """How many queries fit in CUDA_SCRATCH_BYTES of per-query scratch.

    Each query needs a visited byte plus a candidate (float32, int32) slot per
    database vector, and a beam of CUDA_K_MAX + 1 pairs.
    """
    per_query = n_vectors * (1 + 4 + 4) + (CUDA_K_MAX + 1) * (4 + 4) + 8
    return max(1, CUDA_SCRATCH_BYTES // per_query)


def _cuda_layer0(data, offsets, neighbors, queries, entries, ef: int) -> np.ndarray:
    n_queries = queries.shape[0]
    n_vectors = data.shape[0]
    chunk = min(n_queries, _queries_per_launch(n_vectors))

    d_data = _numba_cuda.to_device(np.ascontiguousarray(data))
    d_offsets = _numba_cuda.to_device(offsets)
    # Numba cannot take a zero-length device array, so give it one dummy slot.
    d_neighbors = _numba_cuda.to_device(neighbors if len(neighbors) else np.zeros(1, np.int32))

    # Scratch is allocated once at chunk size and reused by every launch.
    visited = _numba_cuda.device_array((chunk, n_vectors), dtype=np.uint8)
    cand_d = _numba_cuda.device_array((chunk, n_vectors), dtype=np.float32)
    cand_i = _numba_cuda.device_array((chunk, n_vectors), dtype=np.int32)
    cand_size = _numba_cuda.device_array(chunk, dtype=np.int32)
    best_d = _numba_cuda.device_array((chunk, CUDA_K_MAX + 1), dtype=np.float32)
    best_i = _numba_cuda.device_array((chunk, CUDA_K_MAX + 1), dtype=np.int32)
    best_size = _numba_cuda.device_array(chunk, dtype=np.int32)

    out = np.empty((n_queries, ef), dtype=np.int32)
    threads = 128
    for start in range(0, n_queries, chunk):
        stop = min(start + chunk, n_queries)
        rows = stop - start
        d_out = _numba_cuda.device_array((rows, ef), dtype=np.int32)
        blocks = (rows + threads - 1) // threads
        _clear_visited[blocks, threads](visited, rows)
        _layer0_beam[blocks, threads](
            _numba_cuda.to_device(np.ascontiguousarray(queries[start:stop])),
            d_data,
            d_offsets,
            d_neighbors,
            _numba_cuda.to_device(np.ascontiguousarray(entries[start:stop])),
            d_out,
            visited,
            cand_d,
            cand_i,
            cand_size,
            best_d,
            best_i,
            best_size,
            ef,
        )
        out[start:stop] = d_out.copy_to_host()
    _numba_cuda.synchronize()
    return out


if _numba_cuda is not None:

    @_numba_cuda.jit(device=True)
    def _less_key(d1, i1, d2, i2, negated):
        if negated:
            if d1 != d2:
                return d1 > d2
            return i1 < i2
        if d1 != d2:
            return d1 < d2
        return i1 < i2

    @_numba_cuda.jit(device=True)
    def _siftdown(ds, ids, qi, startpos, pos, negated):
        nd = ds[qi, pos]
        ni = ids[qi, pos]
        while pos > startpos:
            parent = (pos - 1) >> 1
            if _less_key(nd, ni, ds[qi, parent], ids[qi, parent], negated):
                ds[qi, pos] = ds[qi, parent]
                ids[qi, pos] = ids[qi, parent]
                pos = parent
            else:
                break
        ds[qi, pos] = nd
        ids[qi, pos] = ni

    @_numba_cuda.jit(device=True)
    def _siftup(ds, ids, qi, size, pos, negated):
        startpos = pos
        nd = ds[qi, pos]
        ni = ids[qi, pos]
        child = 2 * pos + 1
        while child < size:
            right = child + 1
            if right < size and not _less_key(ds[qi, child], ids[qi, child], ds[qi, right], ids[qi, right], negated):
                child = right
            ds[qi, pos] = ds[qi, child]
            ids[qi, pos] = ids[qi, child]
            pos = child
            child = 2 * pos + 1
        ds[qi, pos] = nd
        ids[qi, pos] = ni
        _siftdown(ds, ids, qi, startpos, pos, negated)

    @_numba_cuda.jit(device=True)
    def _heappush(ds, ids, sizes, qi, dist, idx, negated):
        pos = sizes[qi]
        ds[qi, pos] = dist
        ids[qi, pos] = idx
        sizes[qi] = pos + 1
        _siftdown(ds, ids, qi, 0, pos, negated)

    @_numba_cuda.jit(device=True)
    def _heappop(ds, ids, sizes, qi, out_d, out_i, negated):
        out_d[0] = ds[qi, 0]
        out_i[0] = ids[qi, 0]
        last = sizes[qi] - 1
        sizes[qi] = last
        if last > 0:
            ds[qi, 0] = ds[qi, last]
            ids[qi, 0] = ids[qi, last]
            _siftup(ds, ids, qi, last, 0, negated)

    @_numba_cuda.jit(device=True)
    def _squared_l2(q, data, idx, dim):
        acc = np.float32(0.0)
        for d in range(dim):
            diff = q[d] - data[idx, d]
            acc += diff * diff
        return acc

    @_numba_cuda.jit
    def _clear_visited(visited, rows):
        qi = _numba_cuda.blockIdx.x * _numba_cuda.blockDim.x + _numba_cuda.threadIdx.x
        if qi >= rows:
            return
        for j in range(visited.shape[1]):
            visited[qi, j] = 0

    @_numba_cuda.jit
    def _layer0_beam(
        queries, data, offsets, neighbors, entries, out, visited,
        cand_d, cand_i, cand_size, best_d, best_i, best_size, ef,
    ):
        qi = _numba_cuda.blockIdx.x * _numba_cuda.blockDim.x + _numba_cuda.threadIdx.x
        if qi >= queries.shape[0]:
            return
        dim = queries.shape[1]
        n_vectors = data.shape[0]
        q = queries[qi]
        entry = entries[qi]
        d0 = _squared_l2(q, data, entry, dim)
        cand_size[qi] = 0
        best_size[qi] = 0
        _heappush(cand_d, cand_i, cand_size, qi, d0, entry, False)
        _heappush(best_d, best_i, best_size, qi, d0, entry, True)
        visited[qi, entry] = 1

        pop_d = _numba_cuda.local.array(1, dtype=np.float32)
        pop_i = _numba_cuda.local.array(1, dtype=np.int32)
        while cand_size[qi] > 0:
            _heappop(cand_d, cand_i, cand_size, qi, pop_d, pop_i, False)
            if pop_d[0] > best_d[qi, 0]:
                break
            c = pop_i[0]
            for e in range(offsets[c], offsets[c + 1]):
                nbr = neighbors[e]
                if visited[qi, nbr] != 0:
                    continue
                visited[qi, nbr] = 1
                dn = _squared_l2(q, data, nbr, dim)
                if best_size[qi] < ef or dn < best_d[qi, 0]:
                    _heappush(cand_d, cand_i, cand_size, qi, dn, nbr, False)
                    _heappush(best_d, best_i, best_size, qi, dn, nbr, True)
                    if best_size[qi] > ef:
                        _heappop(best_d, best_i, best_size, qi, pop_d, pop_i, True)

        count = best_size[qi]
        for i in range(1, count):
            kd = best_d[qi, i]
            ki = best_i[qi, i]
            j = i
            while j > 0 and _less_key(kd, ki, best_d[qi, j - 1], best_i[qi, j - 1], False):
                best_d[qi, j] = best_d[qi, j - 1]
                best_i[qi, j] = best_i[qi, j - 1]
                j -= 1
            best_d[qi, j] = kd
            best_i[qi, j] = ki
        t = 0
        while t < count and t < ef:
            out[qi, t] = best_i[qi, t]
            t += 1
        while t < ef:
            out[qi, t] = -1
            t += 1

else:  # pragma: no cover
    _layer0_beam = None
    _clear_visited = None
