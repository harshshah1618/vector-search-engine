import heapq
import json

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
        if M < 2:
            raise ValueError("M must be >= 2")  # mL = 1 / log(M)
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
        # tolist() turns float32 into Python floats (exactly), which are much
        # cheaper to compare in the heaps than NumPy scalars.
        d0 = self._dist(q, list(entry_points)).tolist()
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
            for dn, n in zip(self._dist(q, nbrs).tolist(), nbrs):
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

        Distances are computed once per kept node (to all candidates at once),
        so this costs at most m distance calls rather than one per candidate.
        """
        ids = [c for _, c in candidates]
        d = np.array([dc for dc, _ in candidates], dtype=np.float32)
        vecs = self.data[ids]
        shadowed = np.zeros(len(ids), dtype=bool)  # closer to a kept node than to q
        kept, pruned = [], []
        for i, c in enumerate(ids):
            if len(kept) >= m:
                break
            if shadowed[i]:
                pruned.append(c)
                continue
            kept.append(c)
            diff = vecs - vecs[i]
            shadowed |= np.einsum("ij,ij->i", diff, diff) < d
        kept.extend(pruned[: m - len(kept)])
        return kept

    def _prune(self, node: int, layer: int) -> None:
        m_max = self.M0 if layer == 0 else self.M
        nbrs = self.graph[layer][node]
        if len(nbrs) <= m_max:
            return
        d = self._dist(self.data[node], nbrs)
        self.graph[layer][node] = self._select_neighbors(
            self.data[node], list(zip(d.tolist(), nbrs)), m_max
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
        """Run search() for each row of queries. Returns (n_queries, k) ids.

        Rows with fewer than k results are padded with -1, as FAISS does.
        """
        queries = np.asarray(queries, dtype=np.float32).reshape(-1, self.dim)
        out = np.full((len(queries), k), -1, dtype=np.int64)
        for row, q in zip(out, queries):
            found = self.search(q, k, ef)
            row[: len(found)] = found
        return out

    def layer_csr(self, layer: int):
        """One layer as CSR: (offsets of length n + 1, neighbors), both int32."""
        adj = self.graph[layer] if layer < len(self.graph) else {}
        offsets = np.zeros(len(self) + 1, dtype=np.int32)
        for node, nbrs in adj.items():
            offsets[node + 1] = len(nbrs)
        np.cumsum(offsets, out=offsets)
        neighbors = np.empty(int(offsets[-1]), dtype=np.int32)
        for node, nbrs in adj.items():
            start = int(offsets[node])
            neighbors[start : start + len(nbrs)] = nbrs
        return offsets, neighbors

    def save(self, path) -> None:
        """Write the index to an .npz file (no pickling). See ``load``."""
        meta = {
            "dim": self.dim,
            "M": self.M,
            "ef_construction": self.ef_construction,
            "heuristic": self.heuristic,
            "entry": self.entry,
            "max_level": self.max_level,
            "n_layers": len(self.graph),
            "rng": self.rng.bit_generator.state,
        }
        arrays = {
            "meta": np.array(json.dumps(meta)),
            "data": self.data,
            "levels": np.array(self.levels, dtype=np.int32),
        }
        for layer in range(len(self.graph)):
            arrays[f"offsets{layer}"], arrays[f"neighbors{layer}"] = self.layer_csr(layer)
        # A file object keeps np.savez from appending .npz to the given name.
        with open(path, "wb") as f:
            np.savez(f, **arrays)

    @classmethod
    def load(cls, path) -> "HNSW":
        """Read an index written by ``save``. Adding more vectors continues
        exactly where the saved index left off."""
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(f["meta"].item())
            index = cls(meta["dim"], meta["M"], meta["ef_construction"], heuristic=meta["heuristic"])
            index.rng.bit_generator.state = meta["rng"]
            index.data = f["data"]
            levels = f["levels"]
            index.levels = levels.tolist()
            index.entry, index.max_level = meta["entry"], meta["max_level"]
            for layer in range(meta["n_layers"]):
                offsets = f[f"offsets{layer}"].tolist()
                neighbors = f[f"neighbors{layer}"].tolist()
                index.graph.append({
                    node: neighbors[offsets[node] : offsets[node + 1]]
                    for node in np.flatnonzero(levels >= layer).tolist()
                })
        return index
