"""Batched layer-0 HNSW beam search (plan item 4, kernel K3).

Upper layers are a cheap greedy descent, done on the host for all queries at
once. The base layer is the expensive one: it runs for every query with the
same beam loop as the CPU index. The CUDA kernel is ``layer0_search.cu``; the
NumPy path is the reference the kernel is tested against, and it returns
exactly what ``HNSW.search_batch`` does.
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
# Candidate heap slots per query: CAND_FACTOR * ef, but at least CAND_MIN.
CAND_FACTOR = 4
CAND_MIN = 64
# Queries per step of the host-side descent, which bounds its temporaries.
DESCENT_CHUNK = 1024


def layer0_csr(index):
    """CSR of ``index.graph[0]``. Offsets are length n+1, neighbors are int32."""
    return index.layer_csr(0)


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

    if _resolve_backend(backend, ef) == "cuda":
        found = _CudaGraph(data, offsets, neighbors).search(queries, entries, ef)
    else:
        found = _numpy_layer0(data, offsets, neighbors, queries, entries, ef)
    return found.astype(np.int64, copy=False)


class GraphSearcher:
    """A searchable snapshot of an ``HNSW`` index.

    The graph is flattened once, and uploaded once on the first CUDA search, so
    repeated batches only pay for the search. Vectors added to the index later
    are not seen; make a new searcher for those.
    """

    def __init__(self, index, backend="auto"):
        self.dim = index.dim
        self.backend = backend
        self.data = index.data
        self.entry = index.entry
        self.offsets, self.neighbors = layer0_csr(index)
        self.upper = [_padded_layer(index, l) for l in range(index.max_level, 0, -1)]
        self._cuda_graph = None

    def search_batch(self, queries, k: int, ef: int = 50) -> np.ndarray:
        """Approximate k-NN ids of shape (n_queries, k), closest first, padded
        with -1. ``ef`` is raised to at least ``k``, matching ``HNSW.search``."""
        queries = np.asarray(queries, dtype=np.float32).reshape(-1, self.dim)
        if k < 0:
            raise ValueError("k must be >= 0")
        if k == 0 or self.entry is None or len(queries) == 0:
            return np.full((len(queries), k), -1, dtype=np.int64)
        ef = max(int(ef), int(k))
        chosen = _resolve_backend(self.backend, ef)
        entries = np.concatenate([
            self._descend(queries[start : start + DESCENT_CHUNK])
            for start in range(0, len(queries), DESCENT_CHUNK)
        ])
        if chosen == "cuda":
            if self._cuda_graph is None:
                self._cuda_graph = _CudaGraph(self.data, self.offsets, self.neighbors)
            found = self._cuda_graph.search(queries, entries, ef)
        else:
            found = _numpy_layer0(self.data, self.offsets, self.neighbors, queries, entries, ef)
        return found[:, :k].astype(np.int64, copy=False)

    def _descend(self, queries: np.ndarray) -> np.ndarray:
        """Layer-0 entry id of each query.

        Moving to the first closest neighbor until nothing is strictly closer is
        what ``HNSW._search_layer`` does with ``ef=1``.
        """
        cur = np.full(len(queries), self.entry, dtype=np.int32)
        cur_d = _row_dists(self.data, queries, cur)
        for rows, adj in self.upper:
            active = np.arange(len(queries))
            while len(active):
                nbrs = adj[rows[cur[active]]]
                who, slot = np.nonzero(nbrs >= 0)
                d = np.full(nbrs.shape, np.inf, dtype=np.float32)
                d[who, slot] = _row_dists(self.data, queries[active[who]], nbrs[who, slot])
                best = d.argmin(axis=1)
                best_d = np.take_along_axis(d, best[:, None], axis=1)[:, 0]
                best_id = np.take_along_axis(nbrs, best[:, None], axis=1)[:, 0]
                moved = best_d < cur_d[active]
                active = active[moved]
                cur[active], cur_d[active] = best_id[moved], best_d[moved]
        return cur


def search_batch(index, queries, k: int, ef: int = 50, backend="auto") -> np.ndarray:
    """One-off ``GraphSearcher(index, backend).search_batch(queries, k, ef)``.

    Keep a ``GraphSearcher`` around instead when searching more than one batch.
    """
    return GraphSearcher(index, backend).search_batch(queries, k, ef)


def _padded_layer(index, layer: int):
    """An upper layer as (row of each node id, neighbors padded with -1)."""
    adj = index.graph[layer]
    rows = np.full(len(index), -1, dtype=np.int32)
    rows[list(adj)] = np.arange(len(adj))
    width = max(1, max(len(nbrs) for nbrs in adj.values()))
    padded = np.full((len(adj), width), -1, dtype=np.int32)
    for row, nbrs in enumerate(adj.values()):
        padded[row, : len(nbrs)] = nbrs
    return rows, padded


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
    """Squared L2 from each ``data[ids]`` row to ``q`` (one row, or one per id)."""
    diff = data[ids] - q
    return np.einsum("ij,ij->i", diff, diff)


def _numpy_layer0(data, offsets, neighbors, queries, entries, ef: int) -> np.ndarray:
    return np.stack([
        _search_one(q, data, offsets, neighbors, int(entry), ef)
        for q, entry in zip(queries, entries)
    ])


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


def _cand_cap(n_vectors: int, ef: int) -> int:
    """Candidate slots per query. A node is pushed at most once, so n + 1 is enough."""
    return max(ef + 1, min(n_vectors + 1, max(CAND_FACTOR * ef, CAND_MIN)))


def _queries_per_launch(n_vectors: int, ef: int) -> int:
    """How many queries fit in CUDA_SCRATCH_BYTES of per-query scratch.

    Each query needs a visited bit per database vector, plus (float32, int32)
    pairs for the candidate heap and the beam, plus two int32 heap sizes.
    """
    words = (n_vectors + 31) // 32
    per_query = 4 * words + 8 * (_cand_cap(n_vectors, ef) + ef + 1) + 8
    return max(1, CUDA_SCRATCH_BYTES // per_query)


class _CudaGraph:
    """Vectors and layer-0 graph held in device memory."""

    def __init__(self, data, offsets, neighbors):
        self.n_vectors = data.shape[0]
        self.data = _numba_cuda.to_device(np.ascontiguousarray(data))
        self.offsets = _numba_cuda.to_device(offsets)
        # Numba cannot take a zero-length device array, so give it one dummy slot.
        self.neighbors = _numba_cuda.to_device(
            neighbors if len(neighbors) else np.zeros(1, np.int32)
        )

    def search(self, queries, entries, ef: int) -> np.ndarray:
        n_queries = queries.shape[0]
        chunk = min(n_queries, _queries_per_launch(self.n_vectors, ef))
        words = (self.n_vectors + 31) // 32
        cap = _cand_cap(self.n_vectors, ef)

        # Scratch is allocated once at chunk size and reused by every launch.
        visited = _numba_cuda.device_array((chunk, words), dtype=np.uint32)
        cand_d = _numba_cuda.device_array((chunk, cap), dtype=np.float32)
        cand_i = _numba_cuda.device_array((chunk, cap), dtype=np.int32)
        cand_size = _numba_cuda.device_array(chunk, dtype=np.int32)
        best_d = _numba_cuda.device_array((chunk, ef + 1), dtype=np.float32)
        best_i = _numba_cuda.device_array((chunk, ef + 1), dtype=np.int32)
        best_size = _numba_cuda.device_array(chunk, dtype=np.int32)

        out = np.empty((n_queries, ef), dtype=np.int32)
        threads = 128
        for start in range(0, n_queries, chunk):
            stop = min(start + chunk, n_queries)
            rows = stop - start
            d_out = _numba_cuda.device_array((rows, ef), dtype=np.int32)
            _clear_visited[(rows * words + threads - 1) // threads, threads](visited, rows)
            _layer0_beam[(rows + threads - 1) // threads, threads](
                _numba_cuda.to_device(np.ascontiguousarray(queries[start:stop])),
                self.data,
                self.offsets,
                self.neighbors,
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
    def _compact(ds, ids, sizes, qi, bound, keep_ties):
        # Drop candidates that can no longer be expanded; see layer0_search.cu.
        kept = 0
        for i in range(sizes[qi]):
            if ds[qi, i] < bound or (keep_ties and ds[qi, i] == bound):
                ds[qi, kept] = ds[qi, i]
                ids[qi, kept] = ids[qi, i]
                kept += 1
        sizes[qi] = kept
        for i in range(kept // 2 - 1, -1, -1):
            _siftup(ds, ids, qi, kept, i, False)

    @_numba_cuda.jit(device=True)
    def _mark(visited, qi, node):
        # Set the node's visited bit. True if it was not set before.
        bit = np.uint32(1) << np.uint32(node & 31)
        word = visited[qi, node >> 5]
        if word & bit:
            return False
        visited[qi, node >> 5] = word | bit
        return True

    @_numba_cuda.jit(device=True)
    def _squared_l2(q, data, idx, dim):
        acc = np.float32(0.0)
        for d in range(dim):
            diff = q[d] - data[idx, d]
            acc += diff * diff
        return acc

    @_numba_cuda.jit
    def _clear_visited(visited, rows):
        i = _numba_cuda.blockIdx.x * _numba_cuda.blockDim.x + _numba_cuda.threadIdx.x
        words = visited.shape[1]
        if i < rows * words:
            visited[i // words, i % words] = 0

    @_numba_cuda.jit
    def _layer0_beam(
        queries, data, offsets, neighbors, entries, out, visited,
        cand_d, cand_i, cand_size, best_d, best_i, best_size, ef,
    ):
        qi = _numba_cuda.blockIdx.x * _numba_cuda.blockDim.x + _numba_cuda.threadIdx.x
        if qi >= queries.shape[0]:
            return
        dim = queries.shape[1]
        cap = cand_d.shape[1]
        q = queries[qi]
        entry = entries[qi]
        d0 = _squared_l2(q, data, entry, dim)
        cand_size[qi] = 0
        best_size[qi] = 0
        _heappush(cand_d, cand_i, cand_size, qi, d0, entry, False)
        _heappush(best_d, best_i, best_size, qi, d0, entry, True)
        _mark(visited, qi, entry)

        pop_d = _numba_cuda.local.array(1, dtype=np.float32)
        pop_i = _numba_cuda.local.array(1, dtype=np.int32)
        while cand_size[qi] > 0:
            _heappop(cand_d, cand_i, cand_size, qi, pop_d, pop_i, False)
            if pop_d[0] > best_d[qi, 0]:
                break
            c = pop_i[0]
            for e in range(offsets[c], offsets[c + 1]):
                nbr = neighbors[e]
                if not _mark(visited, qi, nbr):
                    continue
                dn = _squared_l2(q, data, nbr, dim)
                if best_size[qi] < ef or dn < best_d[qi, 0]:
                    if cand_size[qi] == cap:
                        _compact(cand_d, cand_i, cand_size, qi, best_d[qi, 0], True)
                        if cand_size[qi] == cap:
                            _compact(cand_d, cand_i, cand_size, qi, best_d[qi, 0], False)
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
