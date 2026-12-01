import numpy as np
import pytest

from gpu.l2 import KERNEL_SOURCE, cuda_available, pairwise_squared_l2
from vecstore.hnsw import HNSW


def _pair(n=40, nq=7, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((n, dim)).astype(np.float32)
    queries = rng.standard_normal((nq, dim)).astype(np.float32)
    return data, queries


def _reference(queries, data):
    """Float64 sum of squares, the distance HNSW._dist is approximating."""
    out = np.empty((len(queries), len(data)), dtype=np.float64)
    for qi, q in enumerate(queries):
        diff = data.astype(np.float64) - q.astype(np.float64)
        out[qi] = np.einsum("ij,ij->i", diff, diff)
    return out


def test_kernel_source_is_present():
    text = KERNEL_SOURCE.read_text(encoding="utf-8")
    assert "batched_squared_l2" in text
    assert "fmaf" in text


def test_matches_squared_l2_and_hnsw_dist():
    data, queries = _pair()
    got = pairwise_squared_l2(queries, data, backend="numpy")
    assert got.shape == (len(queries), len(data))
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, _reference(queries, data), rtol=1e-5, atol=1e-5)

    index = HNSW(dim=data.shape[1])
    index.data = data
    for qi, q in enumerate(queries):
        np.testing.assert_allclose(got[qi], index._dist(q, np.arange(len(data))), rtol=0, atol=0)


def test_zero_distance_on_identical_rows():
    data, _ = _pair(n=5, dim=8)
    got = pairwise_squared_l2(data, data, backend="numpy")
    assert np.allclose(np.diag(got), 0.0, atol=1e-6)


def test_empty_inputs():
    data, queries = _pair()
    assert pairwise_squared_l2(queries[:0], data, backend="numpy").shape == (0, len(data))
    assert pairwise_squared_l2(queries, data[:0], backend="numpy").shape == (len(queries), 0)


def test_rejects_bad_shapes():
    data, queries = _pair()
    with pytest.raises(ValueError):
        pairwise_squared_l2(queries, data[:, :-1], backend="numpy")
    with pytest.raises(ValueError):
        pairwise_squared_l2(queries[0], data, backend="numpy")


@pytest.mark.skipif(not cuda_available(), reason="no CUDA device")
def test_cuda_matches_numpy():
    data, queries = _pair(n=128, nq=13, dim=32, seed=1)
    np.testing.assert_allclose(
        pairwise_squared_l2(queries, data, backend="cuda"),
        pairwise_squared_l2(queries, data, backend="numpy"),
        rtol=1e-5,
        atol=1e-5,
    )
