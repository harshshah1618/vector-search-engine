"""Binary heap of (distance, id) pairs.

The layout matches CPython's ``heapq`` so a beam search built on these
operations pops the same node ``HNSW._search_layer`` would. ``negated=True``
orders by ``(-distance, id)``, which is the max-heap of distances used for
the closest-``ef`` beam: the root is the worst distance, and equal distances
break toward the smaller id.
"""


def less_key(d1, i1, d2, i2, negated: bool) -> bool:
    if negated:
        if d1 != d2:
            return d1 > d2
        return i1 < i2
    if d1 != d2:
        return d1 < d2
    return i1 < i2


def _siftdown(ds, ids, startpos: int, pos: int, negated: bool) -> None:
    nd, ni = ds[pos], ids[pos]
    while pos > startpos:
        parent = (pos - 1) >> 1
        if less_key(nd, ni, ds[parent], ids[parent], negated):
            ds[pos] = ds[parent]
            ids[pos] = ids[parent]
            pos = parent
        else:
            break
    ds[pos] = nd
    ids[pos] = ni


def _siftup(ds, ids, pos: int, negated: bool) -> None:
    endpos = len(ds)
    startpos = pos
    nd, ni = ds[pos], ids[pos]
    child = 2 * pos + 1
    while child < endpos:
        right = child + 1
        if right < endpos and not less_key(ds[child], ids[child], ds[right], ids[right], negated):
            child = right
        ds[pos] = ds[child]
        ids[pos] = ids[child]
        pos = child
        child = 2 * pos + 1
    ds[pos] = nd
    ids[pos] = ni
    _siftdown(ds, ids, startpos, pos, negated)


def heappush(ds, ids, dist, idx, negated: bool) -> None:
    ds.append(dist)
    ids.append(idx)
    _siftdown(ds, ids, 0, len(ds) - 1, negated)


def heappop(ds, ids, negated: bool):
    dist, idx = ds[0], ids[0]
    last_d = ds.pop()
    last_i = ids.pop()
    if ds:
        ds[0] = last_d
        ids[0] = last_i
        _siftup(ds, ids, 0, negated)
    return dist, idx
