import heapq

import numpy as np


class HNSW:
    """Hierarchical Navigable Small World index (Malkov & Yashunin, 2018).

    Distances are squared L2. Node ids are insertion order, so search results
    line up with the indices returned by brute_force.knn on the same data.
    """

    def __init__(
        self,
        dim: int,
        M: int = 16,
        ef_construction: int = 100,
        seed: int = 0,
        heuristic: bool = True,
    ):
        self.dim = dim
        self.heuristic = heuristic
        self.M = M
        self.M0 = 2 * M  # layer 0 gets twice the links, as in the paper
        self.ef_construction = ef_construction
        self.mL = 1.0 / np.log(M)
        self.rng = np.random.default_rng(seed)

        self.data = np.empty((0, dim), dtype=np.float32)
        self.levels = []   # top level of each node
        self.graph = []    # graph[layer][node] -> list of neighbor ids
        self.entry = None
        self.max_level = -1

    def __len__(self) -> int:
        return len(self.levels)

    def _dist(self, q: np.ndarray, ids) -> np.ndarray:
        diff = self.data[ids] - q
        return np.einsum("ij,ij->i", diff, diff)

    def _random_level(self) -> int:
        return int(-np.log(1.0 - self.rng.random()) * self.mL)

    def _search_layer(self, q: np.ndarray, entry_points, ef: int, layer: int):
        """Beam search on one layer. Returns list of (dist, id) sorted ascending."""
        adj = self.graph[layer]
        visited = set(entry_points)
        d0 = self._dist(q, list(entry_points))
        candidates = [(d, e) for d, e in zip(d0, entry_points)]  # min-heap
        heapq.heapify(candidates)
        best = [(-d, e) for d, e in candidates]  # max-heap of current top ef
        heapq.heapify(best)
        while len(best) > ef:
            heapq.heappop(best)

        while candidates:
            d, c = heapq.heappop(candidates)
            if d > -best[0][0]:
                break
            nbrs = [n for n in adj.get(c, ()) if n not in visited]
            if not nbrs:
                continue
            visited.update(nbrs)
            for dn, n in zip(self._dist(q, nbrs), nbrs):
                if len(best) < ef or dn < -best[0][0]:
                    heapq.heappush(candidates, (dn, n))
                    heapq.heappush(best, (-dn, n))
                    if len(best) > ef:
                        heapq.heappop(best)

        return sorted((-d, n) for d, n in best)

    def _select_neighbors(self, q: np.ndarray, candidates, m: int):
        """Pick up to m neighbors from candidates, a list of (dist, id)."""
        candidates = sorted(candidates)
        if not self.heuristic or len(candidates) <= m:
            return [n for _, n in candidates[:m]]
        return self._select_heuristic(candidates, m)

    def _select_heuristic(self, candidates, m: int):
        """Algorithm 4 from the paper (keepPrunedConnections on).

        A candidate is kept only if it is closer to q than to every neighbor
        already kept. This spreads links across directions instead of
        bunching them inside one cluster, which matters a lot on clustered data.
        Pruned candidates fill any leftover slots, closest first.
        """
        kept, pruned = [], []
        for d, c in candidates:
            if len(kept) >= m:
                break
            if kept:
                dk = self._dist(self.data[c], kept)
                if (dk < d).any():
                    pruned.append(c)
                    continue
            kept.append(c)
        kept.extend(pruned[: m - len(kept)])
        return kept

    def _prune(self, node: int, layer: int) -> None:
        m_max = self.M0 if layer == 0 else self.M
        nbrs = self.graph[layer][node]
        if len(nbrs) <= m_max:
            return
        d = self._dist(self.data[node], nbrs)
        self.graph[layer][node] = self._select_neighbors(
            self.data[node], list(zip(d, nbrs)), m_max
        )

    def _insert(self, idx: int) -> None:
        q = self.data[idx]
        level = self._random_level()
        self.levels.append(level)
        while len(self.graph) <= level:
            self.graph.append({})

        if self.entry is None:
            for l in range(level + 1):
                self.graph[l][idx] = []
            self.entry, self.max_level = idx, level
            return

        ep = [self.entry]
        # greedy descent through layers above the new node's level
        for l in range(self.max_level, level, -1):
            ep = [self._search_layer(q, ep, 1, l)[0][1]]

        for l in range(min(level, self.max_level), -1, -1):
            found = self._search_layer(q, ep, self.ef_construction, l)
            m = self.M0 if l == 0 else self.M
            nbrs = self._select_neighbors(q, found, self.M)
            self.graph[l][idx] = nbrs
            for n in nbrs:
                self.graph[l][n].append(idx)
                if len(self.graph[l][n]) > m:
                    self._prune(n, l)
            ep = [n for _, n in found]

        for l in range(self.max_level + 1, level + 1):
            self.graph[l][idx] = []
        if level > self.max_level:
            self.entry, self.max_level = idx, level

    def add(self, vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32).reshape(-1, self.dim)
        start = len(self.data)
        self.data = np.vstack([self.data, vectors])
        for i in range(start, len(self.data)):
            self._insert(i)

    def search(self, query: np.ndarray, k: int, ef: int = 50) -> np.ndarray:
        """Approximate k nearest neighbors of a single query. Returns ids sorted by distance."""
        if self.entry is None:
            return np.empty(0, dtype=np.int64)
        q = np.asarray(query, dtype=np.float32).reshape(self.dim)
        ep = [self.entry]
        for l in range(self.max_level, 0, -1):
            ep = [self._search_layer(q, ep, 1, l)[0][1]]
        found = self._search_layer(q, ep, max(ef, k), 0)
        return np.array([n for _, n in found[:k]], dtype=np.int64)

    def search_batch(self, queries: np.ndarray, k: int, ef: int = 50) -> np.ndarray:
        """Run search() for each row of queries. Returns (n_queries, k) ids."""
        queries = np.asarray(queries, dtype=np.float32).reshape(-1, self.dim)
        return np.stack([self.search(q, k, ef) for q in queries])
