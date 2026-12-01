import numpy as np
import pytest

from gpu.l2 import cuda_available, pairwise_squared_l2
from gpu.topk import KERNEL_SOURCE, topk_indices
from vecstore.brute_force import knn


def test_kernel_source_is_present():
    text = KERNEL_SOURCE.read_text(encoding="utf-8")
    assert "per_query_topk" in text
    assert "constexpr int K_MAX = 256" in text


def test_matches_stable_argsort_and_breaks_ties_by_index():
    distances = np.array(
        [
            [0.5, 0.5, 0.2, 0.5, 0.9],
            [4.0, 1.0, 1.0, 3.0, 0.0],
        ],
        dtype=np.float32,
    )
    got = topk_indices(distances, 3, backend="numpy")
    assert got.tolist() == [[2, 0, 1], [4, 1, 2]]
    expect = np.argsort(distances, axis=1, kind="stable")[:, :3]
    np.testing.assert_array_equal(got, expect)


def test_random_rows_match_smallest_distances():
    rng = np.random.default_rng(2)
    distances = rng.random((12, 50)).astype(np.float32)
    got = topk_indices(distances, 7, backend="numpy")
    taken = np.take_along_axis(distances, got, axis=1)
    expect = np.sort(distances, axis=1)[:, :7]
    np.testing.assert_allclose(taken, expect)


def test_with_batched_l2_matches_brute_force_order():
    rng = np.random.default_rng(3)
    data = rng.standard_normal((80, 16)).astype(np.float32)
    queries = rng.standard_normal((6, 16)).astype(np.float32)
    dists = pairwise_squared_l2(queries, data, backend="numpy")
    got = topk_indices(dists, 5, backend="numpy")
    truth = knn(data, queries, 5)
    for row in range(len(queries)):
        assert set(got[row]).issubset(set(range(len(data))))
        got_d = dists[row, got[row]]
        truth_d = dists[row, truth[row]]
        np.testing.assert_allclose(np.sort(got_d), np.sort(truth_d), rtol=1e-5, atol=1e-5)


def test_rejects_bad_k():
    distances = np.zeros((2, 4), dtype=np.float32)
    with pytest.raises(ValueError):
        topk_indices(distances, 5, backend="numpy")
    assert topk_indices(distances, 0, backend="numpy").shape == (2, 0)


@pytest.mark.skipif(not cuda_available(), reason="no CUDA device")
def test_cuda_matches_numpy():
    rng = np.random.default_rng(4)
    distances = rng.random((9, 40)).astype(np.float32)
    distances[:, 3] = distances[:, 1]
    np.testing.assert_array_equal(
        topk_indices(distances, 6, backend="cuda"),
        topk_indices(distances, 6, backend="numpy"),
    )


@pytest.mark.skipif(not cuda_available(), reason="no CUDA device")
def test_cuda_handles_inf_huge_and_nan():
    distances = np.array(
        [
            [np.inf, np.inf, 1.0, np.inf, 2e38],
            [3e38, np.nan, 0.5, np.nan, 3e38],
            [np.nan, 4.0, np.nan, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    for k in (1, 3, 5):
        np.testing.assert_array_equal(
            topk_indices(distances, k, backend="cuda"),
            topk_indices(distances, k, backend="numpy"),
        )
