import numpy as np

from benchmarks.recall import recall_at_k
from vecstore.brute_force import knn
from vecstore.hnsw import HNSW


def _data(n=2000, dim=32, nq=50, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, dim)).astype(np.float32), rng.standard_normal((nq, dim)).astype(np.float32)


def test_empty_index():
    assert len(HNSW(dim=4).search(np.zeros(4), k=5)) == 0


def test_finds_exact_point():
    data, _ = _data(n=500)
    index = HNSW(dim=data.shape[1], M=8, ef_construction=64)
    index.add(data)
    assert len(index) == 500
    for i in (0, 123, 499):
        assert index.search(data[i], k=1)[0] == i


def test_degree_bounds():
    data, _ = _data(n=1000)
    index = HNSW(dim=data.shape[1], M=8, ef_construction=64)
    index.add(data)
    for layer, adj in enumerate(index.graph):
        cap = index.M0 if layer == 0 else index.M
        assert all(len(v) <= cap for v in adj.values())
        assert all(i not in v for i, v in adj.items())


def test_recall_vs_brute_force():
    data, q = _data()
    index = HNSW(dim=data.shape[1], M=16, ef_construction=100)
    index.add(data)
    truth = knn(data, q, 10)
    found = index.search_batch(q, k=10, ef=100)
    assert recall_at_k(found, truth, 10) > 0.9


def test_incremental_add_matches_shape():
    data, q = _data(n=600)
    index = HNSW(dim=data.shape[1], M=8)
    index.add(data[:300])
    index.add(data[300:])
    assert len(index) == 600
    assert index.search_batch(q[:5], k=10).shape == (5, 10)


def _clustered(n=3000, dim=16, n_clusters=30, nq=100, seed=1):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim)) * 10
    labels = rng.integers(0, n_clusters, n + nq)
    pts = (centers[labels] + rng.standard_normal((n + nq, dim))).astype(np.float32)
    return pts[:n], pts[n:]


def test_heuristic_keeps_degree_bounds():
    data, _ = _clustered(n=1000)
    index = HNSW(dim=data.shape[1], M=8, heuristic=True)
    index.add(data)
    for layer, adj in enumerate(index.graph):
        cap = index.M0 if layer == 0 else index.M
        assert all(len(v) <= cap for v in adj.values())


def test_heuristic_not_worse_on_clustered_data():
    data, q = _clustered()
    truth = knn(data, q, 10)
    recalls = {}
    for h in (False, True):
        index = HNSW(dim=data.shape[1], M=8, ef_construction=64, heuristic=h)
        index.add(data)
        recalls[h] = recall_at_k(index.search_batch(q, k=10, ef=32), truth, 10)
    assert recalls[True] > recalls[False]
    assert recalls[True] > 0.9
