import numpy as np
import pytest
from vecstore.brute_force import knn


def test_knn_matches_naive():
    rng = np.random.default_rng(0)
    data = rng.standard_normal((200, 16))
    q = rng.standard_normal((5, 16))
    naive = np.argsort(((q[:, None, :] - data[None]) ** 2).sum(-1), axis=1)[:, :10]
    assert (knn(data, q, 10) == naive).all()


def test_knn_chunks_agree_and_k_is_checked():
    rng = np.random.default_rng(1)
    data = rng.standard_normal((50, 8)).astype(np.float32)
    q = rng.standard_normal((11, 8)).astype(np.float32)
    assert (knn(data, q, 5, chunk=4) == knn(data, q, 5)).all()
    assert knn(data, q, 50).shape == (11, 50)
    for k in (0, 51):
        with pytest.raises(ValueError):
            knn(data, q, k)
