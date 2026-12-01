"""Recall@k vs query throughput and latency for our HNSW, optionally next to FAISS and CUDA.

Examples:
    python -m benchmarks.run --dataset clustered --n 10000
    python -m benchmarks.run --hdf5 data/fashion-mnist-784-euclidean.hdf5 --n 20000 --faiss

    # the whole train split; the index is built once and reused afterwards
    python -m benchmarks.run --hdf5 data/sift-128-euclidean.hdf5 --n 0 --nq 1000 \\
        --index data/sift-1m.npz --faiss --csv results/sift-1m.csv
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from benchmarks.recall import recall_at_k
from vecstore.brute_force import knn
from vecstore.hnsw import HNSW

# Single-query latency is sampled on this many queries at most.
LATENCY_QUERIES = 200
# Throughput is the best of this many passes, as in ann-benchmarks. The first
# pass over a big index is slower because its memory is still cold.
REPEATS = 3
HEADER = ["method", "ef", "recall", "qps", "build_s", "p50_ms", "p95_ms"]


def synthetic(kind: str, n: int, nq: int, dim: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        pts = rng.standard_normal((n + nq, dim))
    elif kind == "clustered":
        centers = rng.standard_normal((50, dim)) * 10
        pts = centers[rng.integers(0, 50, n + nq)] + rng.standard_normal((n + nq, dim))
    else:
        raise ValueError(f"unknown dataset {kind}")
    pts = pts.astype(np.float32)
    return pts[:n], pts[n:]


def load_hdf5(path: str, n: int, nq: int):
    """ann-benchmarks format: 'train', 'test' (and 'neighbors', which we ignore
    because ground truth changes once train is subsampled)."""
    import h5py

    with h5py.File(path, "r") as f:
        train = np.asarray(f["train"][: n or None], dtype=np.float32)
        test = np.asarray(f["test"][:nq], dtype=np.float32)
    return train, test


def time_queries(fn, queries):
    t = time.perf_counter()
    found = fn(queries)
    return found, len(queries) / (time.perf_counter() - t)


def latency_ms(fn, queries):
    """Median and 95th percentile of one-query-at-a-time calls, in milliseconds."""
    times = []
    for q in queries[:LATENCY_QUERIES]:
        t = time.perf_counter()
        fn(q[None])
        times.append((time.perf_counter() - t) * 1e3)
    return tuple(np.percentile(times, [50, 95]))


def measure(method, ef, fn, queries, truth, k, build):
    runs = [time_queries(fn, queries) for _ in range(REPEATS)]
    found, qps = runs[0][0], max(q for _, q in runs)
    return (method, ef, recall_at_k(found, truth, k), qps, build, *latency_ms(fn, queries))


def build_ours(data, M, ef_c, heuristic=True, path=None):
    """Build our index, or load it from ``path`` if it was saved there before.

    Returns (index, build seconds). The build time is kept in a json file next
    to the saved index, so a reused index still reports what it cost.
    """
    path = Path(path) if path else None
    settings = {"n": len(data), "dim": data.shape[1], "M": M, "ef_c": ef_c, "heuristic": heuristic}
    sidecar = path.with_suffix(path.suffix + ".json") if path else None
    if path and path.exists() and sidecar.exists():
        info = json.loads(sidecar.read_text())
        if info["settings"] != settings:
            raise ValueError(f"{path} was built with {info['settings']}, not {settings}")
        index = HNSW.load(path)
        if not np.array_equal(index.data, data):
            raise ValueError(f"{path} was built on different vectors")
        return index, info["build_s"]

    index = HNSW(dim=data.shape[1], M=M, ef_construction=ef_c, heuristic=heuristic)
    step = max(10_000, len(data) // 20)
    t = time.perf_counter()
    for start in range(0, len(data), step):
        index.add(data[start : start + step])
        if len(data) > step:
            print(f"  built {len(index)}/{len(data)} in {time.perf_counter() - t:.0f}s", flush=True)
    build = time.perf_counter() - t
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        index.save(path)
        sidecar.write_text(json.dumps({"settings": settings, "build_s": build}))
    return index, build


def bench_ours(index, build, queries, truth, k, efs):
    return [
        measure("hnsw-numpy", ef, lambda q: index.search_batch(q, k, ef), queries, truth, k, build)
        for ef in efs
    ]


def bench_exact(data, queries, truth, k):
    return [measure("exact-numpy", 0, lambda q: knn(data, q, k), queries, truth, k, 0.0)]


def bench_gpu(index, build, queries, truth, k, efs):
    """CUDA exact search and CUDA layer-0 HNSW search on the index built on the CPU."""
    from gpu.exact import ExactSearcher
    from gpu.l2 import CUDA_SIMULATED
    from gpu.layer0 import GraphSearcher

    tag = "cudasim" if CUDA_SIMULATED else "cuda"  # simulated timings mean nothing
    exact = ExactSearcher(index.data, backend="cuda")
    rows = [measure(f"exact-{tag}", 0, lambda q: exact.search_batch(q, k), queries, truth, k, 0.0)]
    graph = GraphSearcher(index, backend="cuda")
    for ef in efs:
        fn = lambda q: graph.search_batch(q, k, ef)
        rows.append(measure(f"hnsw-{tag}", ef, fn, queries, truth, k, build))
    return rows


def bench_faiss(data, queries, truth, k, M, ef_c, efs):
    import faiss

    faiss.omp_set_num_threads(1)  # keep it comparable to our single-threaded search
    index = faiss.IndexHNSWFlat(data.shape[1], M)
    index.hnsw.efConstruction = ef_c
    t = time.perf_counter()
    index.add(data)
    build = time.perf_counter() - t
    rows = []
    for ef in efs:
        index.hnsw.efSearch = ef
        fn = lambda q: index.search(q, k)[1]
        rows.append(measure("faiss-hnsw", ef, fn, queries, truth, k, build))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", default="clustered", choices=["clustered", "gaussian"])
    p.add_argument("--hdf5", help="ann-benchmarks .hdf5 file, overrides --dataset")
    p.add_argument("--n", type=int, default=10000, help="number of base vectors, 0 for all of an hdf5 file")
    p.add_argument("--nq", type=int, default=200, help="number of queries")
    p.add_argument("--dim", type=int, default=32, help="dimension for synthetic data")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("-M", type=int, default=16)
    p.add_argument("--ef-construction", type=int, default=100)
    p.add_argument("--ef", type=int, nargs="+", default=[10, 20, 40, 80, 160])
    p.add_argument("--faiss", action="store_true", help="also run faiss IndexHNSWFlat")
    p.add_argument("--exact", action="store_true", help="also time the brute-force baseline")
    p.add_argument("--gpu", action="store_true", help="also run the CUDA kernels (needs a CUDA device)")
    p.add_argument("--index", help="save our index to this .npz file, or reuse it if it exists")
    p.add_argument("--csv", help="write results to this csv file")
    args = p.parse_args(argv)
    if args.gpu:  # fail before the build, which can take a long time
        from gpu.l2 import cuda_available

        if not cuda_available():
            raise RuntimeError("--gpu needs a CUDA device and numba (requirements-gpu.txt)")

    if args.hdf5:
        data, queries = load_hdf5(args.hdf5, args.n, args.nq)
        name = args.hdf5
    else:
        data, queries = synthetic(args.dataset, args.n, args.nq, args.dim)
        name = args.dataset
    print(f"{name}: {len(data)} x {data.shape[1]}, {len(queries)} queries, k={args.k}", flush=True)

    truth = knn(data, queries, args.k)
    index, build = build_ours(data, args.M, args.ef_construction, path=args.index)
    rows = bench_exact(data, queries, truth, args.k) if args.exact else []
    rows += bench_ours(index, build, queries, truth, args.k, args.ef)
    if args.faiss:
        rows += bench_faiss(data, queries, truth, args.k, args.M, args.ef_construction, args.ef)
    if args.gpu:
        rows += bench_gpu(index, build, queries, truth, args.k, args.ef)

    print(f"{'method':<14}{'ef':>5}{'recall':>9}{'qps':>11}{'build_s':>9}{'p50_ms':>9}{'p95_ms':>9}")
    for method, ef, rec, qps, secs, p50, p95 in rows:
        print(f"{method:<14}{ef:>5}{rec:>9.3f}{qps:>11.0f}{secs:>9.1f}{p50:>9.3f}{p95:>9.3f}")

    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([f"recall@{args.k}" if h == "recall" else h for h in HEADER])
            w.writerows(
                (method, ef, *(f"{v:.6g}" for v in rest)) for method, ef, *rest in rows
            )
    return rows


if __name__ == "__main__":
    main()
