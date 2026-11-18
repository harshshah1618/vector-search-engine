import numpy as np
from vecstore.brute_force import knn


def test_knn_matches_naive():
    rng = np.random.default_rng(0)
    data = rng.standard_normal((200, 16))
    q = rng.standard_normal((5, 16))
    naive = np.argsort(((q[:, None, :] - data[None]) ** 2).sum(-1), axis=1)[:, :10]
    assert (knn(data, q, 10) == naive).all()
