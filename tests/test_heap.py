import heapq

import numpy as np

from gpu.heap import heappop, heappush


def _check(values, negated):
    heap = []
    ds, ids = [], []
    for dist, idx in values:
        if negated:
            heapq.heappush(heap, (-dist, idx))
        else:
            heapq.heappush(heap, (dist, idx))
        heappush(ds, ids, dist, idx, negated)
        root_d, root_i = heap[0]
        if negated:
            root_d = -root_d
        assert (ds[0], ids[0]) == (root_d, root_i)

    while heap:
        expect_d, expect_i = heapq.heappop(heap)
        if negated:
            expect_d = -expect_d
        got_d, got_i = heappop(ds, ids, negated)
        assert (got_d, got_i) == (expect_d, expect_i)
    assert ds == [] and ids == []


def test_min_heap_matches_heapq():
    rng = np.random.default_rng(0)
    values = [(float(d), i) for i, d in enumerate(rng.random(80))]
    _check(values, negated=False)


def test_beam_heap_matches_negated_heapq():
    rng = np.random.default_rng(1)
    dists = rng.random(60).astype(np.float32)
    dists[::5] = dists[0]
    values = [(d, i) for i, d in enumerate(dists)]
    _check(values, negated=True)
