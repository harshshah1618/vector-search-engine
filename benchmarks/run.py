"""Recall@k vs query throughput for our HNSW, optionally next to FAISS.

Examples:
    python -m benchmarks.run --dataset clustered --n 10000
    python -m benchmarks.run --hdf5 data/fashion-mnist-784-euclidean.hdf5 --n 20000 --faiss
"""
import argparse
import csv
import time

import numpy as np

from benchmarks.recall import recall_at_k
from vecstore.brute_force import knn
from vecstore.hnsw import HNSW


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


def bench_ours(data, queries, truth, k, M, ef_c, efs, heuristic=True):
    index = HNSW(dim=data.shape[1], M=M, ef_construction=ef_c, heuristic=heuristic)
    t = time.perf_counter()
    index.add(data)
    build = time.perf_counter() - t
    rows = []
    for ef in efs:
        found, qps = time_queries(lambda q: index.search_batch(q, k, ef), queries)
        rows.append(("hnsw-numpy", ef, recall_at_k(found, truth, k), qps, build))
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
        found, qps = time_queries(lambda q: index.search(q, k)[1], queries)
        rows.append(("faiss-hnsw", ef, recall_at_k(found, truth, k), qps, build))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", default="clustered", choices=["clustered", "gaussian"])
    p.add_argument("--hdf5", help="ann-benchmarks .hdf5 file, overrides --dataset")
    p.add_argument("--n", type=int, default=10000, help="number of base vectors")
    p.add_argument("--nq", type=int, default=200, help="number of queries")
    p.add_argument("--dim", type=int, default=32, help="dimension for synthetic data")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("-M", type=int, default=16)
    p.add_argument("--ef-construction", type=int, default=100)
    p.add_argument("--ef", type=int, nargs="+", default=[10, 20, 40, 80, 160])
    p.add_argument("--faiss", action="store_true", help="also run faiss IndexHNSWFlat")
    p.add_argument("--csv", help="write results to this csv file")
    args = p.parse_args(argv)

    if args.hdf5:
        data, queries = load_hdf5(args.hdf5, args.n, args.nq)
        name = args.hdf5
    else:
        data, queries = synthetic(args.dataset, args.n, args.nq, args.dim)
        name = args.dataset
    print(f"{name}: {len(data)} x {data.shape[1]}, {len(queries)} queries, k={args.k}")

    truth = knn(data, queries, args.k)
    rows = bench_ours(data, queries, truth, args.k, args.M, args.ef_construction, args.ef)
    if args.faiss:
        rows += bench_faiss(data, queries, truth, args.k, args.M, args.ef_construction, args.ef)

    print(f"{'method':<12}{'ef':>6}{'recall':>9}{'qps':>11}{'build_s':>9}")
    for method, ef, rec, qps, build in rows:
        print(f"{method:<12}{ef:>6}{rec:>9.3f}{qps:>11.0f}{build:>9.1f}")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["method", "ef", f"recall@{args.k}", "qps", "build_s"])
            w.writerows(rows)
    return rows


if __name__ == "__main__":
    main()
