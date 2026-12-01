import numpy as np
import pytest

import gpu.layer0 as layer0
from gpu.exact import ExactSearcher
from gpu.l2 import cuda_available
from gpu.layer0 import GraphSearcher, layer0_csr, search_batch, search_layer0
from vecstore.brute_force import knn
from vecstore.hnsw import HNSW

needs_cuda = pytest.mark.skipif(not cuda_available(), reason="no CUDA device")


def _build(n=600, dim=12, nq=25, seed=0, M=6, integers=0):
    rng = np.random.default_rng(seed)
    if integers:  # exact float32 distances; the smaller the range, the more ties
        pts = rng.integers(0, integers, (n + nq, dim)).astype(np.float32)
    else:
        pts = rng.standard_normal((n + nq, dim)).astype(np.float32)
    index = HNSW(dim=dim, M=M, ef_construction=40, seed=seed)
    index.add(pts[:n])
    return index, pts[n:]


def test_csr_matches_graph():
    index, _ = _build()
    offsets, neighbors = layer0_csr(index)
    assert offsets.dtype == neighbors.dtype == np.int32
    assert len(offsets) == len(index) + 1
    for node, nbrs in index.graph[0].items():
        assert neighbors[offsets[node] : offsets[node + 1]].tolist() == nbrs


@pytest.mark.parametrize("integers", [0, 4])
@pytest.mark.parametrize("ef", [1, 10, 60])
def test_numpy_beam_equals_hnsw(integers, ef):
    index, queries = _build(integers=integers)
    assert index.max_level >= 2  # otherwise the descent is not exercised
    got = search_batch(index, queries, k=5, ef=ef, backend="numpy")
    np.testing.assert_array_equal(got, index.search_batch(queries, k=5, ef=ef))


def test_descent_equals_hnsw_in_chunks(monkeypatch):
    index, queries = _build()
    want = []
    for q in queries:
        ep = [index.entry]
        for level in range(index.max_level, 0, -1):
            ep = [index._search_layer(q, ep, 1, level)[0][1]]
        want.append(ep[0])
    assert GraphSearcher(index)._descend(queries).tolist() == want
    monkeypatch.setattr(layer0, "DESCENT_CHUNK", 7)
    np.testing.assert_array_equal(
        GraphSearcher(index, "numpy").search_batch(queries, 5, 30),
        index.search_batch(queries, 5, 30),
    )


def test_pads_with_minus_one():
    index, queries = _build(n=4)
    got = search_batch(index, queries, k=10, ef=20, backend="numpy")
    assert got.shape == (len(queries), 10)
    assert (np.sort(got[:, :4], axis=1) == np.arange(4)).all()
    assert (got[:, 4:] == -1).all()
    np.testing.assert_array_equal(got, index.search_batch(queries, k=10, ef=20))


def test_empty_cases():
    index, queries = _build(n=50)
    empty = HNSW(dim=index.dim)
    assert (search_batch(empty, queries, k=3) == -1).all()
    assert search_batch(empty, queries, k=3).shape == (len(queries), 3)
    assert search_batch(index, queries[:0], k=3).shape == (0, 3)
    assert search_batch(index, queries, k=0).shape == (len(queries), 0)


def test_rejects_bad_arguments():
    index, queries = _build(n=50)
    offsets, neighbors = layer0_csr(index)
    entries = np.zeros(len(queries), dtype=np.int32)
    with pytest.raises(ValueError):
        search_batch(index, queries, k=-1)
    with pytest.raises(ValueError):
        search_batch(index, queries, k=3, backend="opencl")
    with pytest.raises(ValueError):
        search_layer0(index.data, offsets, neighbors, queries, entries, ef=0)
    with pytest.raises(ValueError):
        search_layer0(index.data, offsets, neighbors, queries, entries[1:], ef=5)
    with pytest.raises(ValueError):
        search_layer0(index.data, offsets[1:], neighbors, queries, entries, ef=5)


def test_launch_size_at_sift_scale():
    # 1M vectors: a launch has to hold far more queries than one block of 128.
    assert layer0._queries_per_launch(1_000_000, 100) > 1500
    assert layer0._queries_per_launch(10**12, 100) == 1


def test_exact_searcher_matches_brute_force(monkeypatch):
    index, queries = _build()
    truth = knn(index.data, queries, 10)
    searcher = ExactSearcher(index.data, backend="numpy")
    np.testing.assert_array_equal(searcher.search_batch(queries, 10), truth)
    monkeypatch.setattr("gpu.exact.CUDA_SCRATCH_BYTES", 4 * len(index) * 3)
    np.testing.assert_array_equal(searcher.search_batch(queries, 10), truth)
    assert searcher.search_batch(queries, 0).shape == (len(queries), 0)
    with pytest.raises(ValueError):
        searcher.search_batch(queries, len(index) + 1)


# The tests below run on a GPU, or in Numba's simulator with NUMBA_ENABLE_CUDASIM=1.


@needs_cuda
@pytest.mark.parametrize("ef", [1, 10, 60])
def test_cuda_matches_numpy_exactly_on_integers(ef):
    index, queries = _build(n=300, nq=8, integers=4)
    np.testing.assert_array_equal(
        search_batch(index, queries, 5, ef, backend="cuda"),
        search_batch(index, queries, 5, ef, backend="numpy"),
    )


@needs_cuda
def test_cuda_small_launches_and_small_heap(monkeypatch):
    # A range of 1000 gives almost no ties, so even the smallest candidate heap
    # has to return exactly what the unbounded NumPy one does.
    index, queries = _build(n=1200, nq=20, integers=1000)
    want = search_batch(index, queries, 12, 12, backend="numpy")
    monkeypatch.setattr(layer0, "_queries_per_launch", lambda n, ef: 3)
    monkeypatch.setattr(layer0, "_cand_cap", lambda n, ef: ef + 1)
    searcher = GraphSearcher(index, backend="cuda")
    for _ in range(2):  # the second batch reuses the uploaded graph
        np.testing.assert_array_equal(searcher.search_batch(queries, 12, 12), want)


@needs_cuda
def test_cuda_isolated_node_and_ef_limit():
    index, queries = _build(n=1, nq=3)
    assert search_batch(index, queries, 2, 4, backend="cuda").tolist() == [[0, -1]] * 3
    with pytest.raises(RuntimeError):
        search_batch(index, queries, 2, layer0.CUDA_K_MAX + 1, backend="cuda")


@needs_cuda
def test_cuda_exact_searcher(monkeypatch):
    index, queries = _build(n=60, nq=6, integers=4)
    want = ExactSearcher(index.data, backend="numpy").search_batch(queries, 7)
    monkeypatch.setattr("gpu.exact.CUDA_SCRATCH_BYTES", 4 * len(index) * 4)
    np.testing.assert_array_equal(
        ExactSearcher(index.data, backend="cuda").search_batch(queries, 7), want
    )
