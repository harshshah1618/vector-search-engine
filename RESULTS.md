# Results

An HNSW index written from scratch in NumPy, compared with FAISS `IndexHNSWFlat`
and with exact search.

**Summary**

- **Recall is on par with FAISS.** At the same `M`, `ef_construction` and `ef`, ours
  is equal or slightly higher on all three datasets. On SIFT-1M at `ef=160` it is
  0.992 against 0.989.
- **Search is 4 to 6 times slower than FAISS at matched recall above 0.96** on the
  two real datasets, and about 6 times on SIFT-1M at recall 0.97 to 0.99 (FAISS
  interpolated between its measured points). The gap grows to about 9 times on
  SIFT-1M at recall 0.71 (`ef=10`), and is 16 to 21 times on the small synthetic
  set, where per-call Python overhead dominates.
- **Build is 14 to 17 times slower than FAISS** on the real datasets (30 times on the synthetic one).
- **HNSW beats brute force by 57 times in single-query latency** on SIFT-1M at 0.992
  recall (1.24 ms against 70 ms). In batches the gap is 6.6 times, because brute
  force becomes one large matrix product.
- **On a Discovery GPU, batched search is 2.5 to 2.9 times faster than single-thread FAISS at recall 0.97 to 0.99**,
  and 28 to 32 times faster than our NumPy search. Recall matches the NumPy search
  at every `ef`. One query at a time, CUDA is 10 to 11 times slower than NumPy.
  Exact CUDA search is 140 qps. The index is still built on the CPU.

## Setup

- `M=16`, `ef_construction=100`, `k=10`, 1,000 queries, squared L2.
- Apple M5, Python 3.10.7, NumPy 2.2.6, FAISS 1.16.0. FAISS and BLAS were limited to one thread.
- Ground truth is our own exact search. On 300 queries it agrees with the neighbors
  shipped with the datasets: 1.000 on Fashion-MNIST, and 0.999 on SIFT, where all
  distances match and only tied ids differ.
- qps is the best of three passes over all queries. Latency is measured separately,
  one query per call, over 200 queries.
- Our SIFT-1M and Fashion-MNIST build times are from one run each. Tests ran on
  other cores during the SIFT-1M build, so that number is slightly pessimistic.

## SIFT-1M (1,000,000 x 128)

![SIFT-1M](results/sift-1m.png)

| ef | recall@10 (ours) | qps (ours) | p50 / p95 ms (ours) | recall@10 (FAISS) | qps (FAISS) | p50 / p95 ms (FAISS) |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.707 | 5,970 | 0.167 / 0.212 | 0.685 | 60.9k | 0.018 / 0.026 |
| 20 | 0.835 | 4,054 | 0.243 / 0.311 | 0.814 | 38.4k | 0.028 / 0.039 |
| 40 | 0.921 | 2,575 | 0.397 / 0.451 | 0.909 | 22.4k | 0.047 / 0.057 |
| 80 | 0.973 | 1,488 | 0.688 / 0.755 | 0.964 | 11.8k | 0.089 / 0.104 |
| 160 | 0.992 | 801 | 1.242 / 1.373 | 0.989 | 6,055 | 0.169 / 0.194 |
| 320 | 0.998 | 438 | 2.280 / 2.588 | 0.997 | 2,973 | 0.342 / 0.391 |

Build: 1,321 s (ours), 94.4 s (FAISS). Brute force: 122 qps in batches of 256, 70 ms for a single query.

## SIFT-1M on a Discovery GPU (1,000,000 x 128)

![SIFT-1M on a Discovery GPU](results/sift-1m-gpu.png)

Slurm job 15305458 on the USC CARC Discovery `gpu` partition, node `e21-04`. The job
asked for one GPU (`--gpus-per-task=1`). Same index settings as the table above
(`M=16`, `ef_construction=100`, `k=10`), but 10,000 queries, and NumPy and FAISS ran
on that node's CPU. The qps here is not comparable to the Apple M5 table. Our CUDA
search has the same recall@10 as our NumPy search at every `ef`, so those two share
one recall column.

| ef | recall@10 (ours) | qps (NumPy) | p50 / p95 ms (NumPy) | qps (CUDA) | p50 / p95 ms (CUDA) | recall@10 (FAISS) | qps (FAISS) | p50 / p95 ms (FAISS) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.733 | 1,746 | 0.589 / 0.723 | 24.0k | 5.759 / 7.604 | 0.700 | 23.8k | 0.049 / 0.070 |
| 20 | 0.850 | 1,233 | 0.820 / 1.038 | 20.9k | 8.535 / 11.280 | 0.828 | 15.2k | 0.073 / 0.101 |
| 40 | 0.930 | 788 | 1.287 / 1.470 | 17.0k | 13.756 / 16.358 | 0.919 | 9,158 | 0.118 / 0.144 |
| 80 | 0.974 | 456 | 2.236 / 2.461 | 12.6k | 24.411 / 28.469 | 0.968 | 5,148 | 0.210 / 0.247 |
| 160 | 0.992 | 252 | 4.057 / 4.440 | 8,083 | 45.557 / 53.328 | 0.989 | 2,797 | 0.376 / 0.448 |

Build: 4,567 s (ours, on the CPU), 227.4 s (FAISS). Exact CUDA search: 140 qps,
recall@10 0.999, 257 ms for a single query (p95 258 ms).

In a batch, CUDA search is about the same speed as single-thread FAISS at `ef=10`
(24.0k against 23.8k qps) and 2.9 times faster at `ef=160`. At recall 0.97 to 0.99
that is 2.5 to 2.9 times faster than FAISS and 28 to 32 times faster than our NumPy
search. One query at a time, CUDA is 10 to 11 times slower than NumPy and about 120
times slower than FAISS, because launching the kernel costs more than the walk. At
`ef=160`, batched HNSW on the GPU does about 58 times as many queries per second as
exact CUDA search (8,083 against 140).

pytest on that node: 64 passed, 1 skipped, 6 warnings, in 51.30s. The skip is
`test_gpu_flag_fails_without_cuda`, which only runs when there is no CUDA device.
The warnings are Numba low-occupancy warnings on the small test grids.

## Fashion-MNIST (60,000 x 784)

![Fashion-MNIST](results/fashion-mnist.png)

| ef | recall@10 (ours) | qps (ours) | p50 / p95 ms (ours) | recall@10 (FAISS) | qps (FAISS) | p50 / p95 ms (FAISS) |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.967 | 4,785 | 0.206 / 0.259 | 0.927 | 41.2k | 0.026 / 0.035 |
| 20 | 0.989 | 3,339 | 0.305 / 0.397 | 0.974 | 27.0k | 0.041 / 0.055 |
| 40 | 0.997 | 2,191 | 0.489 / 0.672 | 0.993 | 16.5k | 0.062 / 0.082 |
| 80 | 0.999 | 1,353 | 0.736 / 0.959 | 0.997 | 9,610 | 0.105 / 0.136 |
| 160 | 1.000 | 789 | 1.200 / 1.573 | 0.999 | 5,473 | 0.185 / 0.227 |
| 320 | 1.000 | 480 | 2.068 / 2.619 | 0.999 | 2,971 | 0.335 / 0.401 |

Build: 113 s (ours), 6.8 s (FAISS). Brute force: 1,990 qps in batches of 256, 25 ms for a single query.

## Clustered synthetic (10,000 x 32, 50 blobs)

![Clustered](results/clustered-10k.png)

| ef | recall@10 (ours) | qps (ours) | p50 / p95 ms (ours) | recall@10 (FAISS) | qps (FAISS) | p50 / p95 ms (FAISS) |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.982 | 12.0k | 0.085 / 0.095 | 0.932 | 394.7k | 0.004 / 0.005 |
| 20 | 0.999 | 8,689 | 0.116 / 0.127 | 0.989 | 239.4k | 0.006 / 0.007 |
| 40 | 1.000 | 6,283 | 0.165 / 0.180 | 0.999 | 134.3k | 0.009 / 0.010 |
| 80 | 1.000 | 4,864 | 0.208 / 0.226 | 1.000 | 68.5k | 0.016 / 0.018 |
| 160 | 1.000 | 3,684 | 0.275 / 0.304 | 1.000 | 32.5k | 0.033 / 0.035 |

Build: 4.8 s (ours), 0.16 s (FAISS). Brute force: 17.4k qps in batches of 256, 0.19 ms for a single query.

At this size batched brute force beats our HNSW at every `ef`: scanning 10k short
vectors with BLAS is cheaper than walking a graph in Python.

## What made a difference

- **Neighbor-selection heuristic.** On 5k clustered points with `M=8` it took
  recall@10 at `ef=50` from 0.72 to 1.00 (from the commit that added it).
- **Fewer distance calls during construction.** The heuristic now makes one distance
  call per kept neighbor instead of one per candidate, and the heaps compare Python
  floats instead of NumPy scalars. On 5k points the build is 1.5 to 2.7 times faster,
  and the graph is identical, link for link.
- **GPU scratch memory.** The layer-0 kernel used 9 bytes per database vector per
  query, so a 256 MB launch held 28 queries at 1M vectors. A visited bitmap and a
  bounded candidate heap bring that to about 2,000 queries, with the same results.
- **Upload once.** `GraphSearcher` keeps the graph on the device and vectorizes the
  upper-layer descent. Before, each batch rebuilt and re-uploaded the whole graph.

## Status of the CUDA port

| Check | Result |
|---|---|
| `.cu` sources built for the host and run against NumPy | pass |
| `.cu` sources compiled to PTX (clang, sm_70) | pass |
| Numba kernels run in Numba's CUDA simulator against NumPy | pass |
| Numba kernels type-checked and lowered for CUDA 7.0 | pass |
| Run on a Discovery GPU | pass (job 15305458, node `e21-04`) |
| GPU timings | [results/sift-1m-gpu.csv](results/sift-1m-gpu.csv) |

pytest there: 64 passed, 1 skipped, 6 warnings, in 51.30s. See the Discovery section
above for what the skip and the warnings were.

The port only covers search. It cannot close the build-time gap, because
construction still runs on the CPU (4,567 s against 227 s for FAISS on that node).
See [gpu/README.md](gpu/README.md) for the commands that produce the GPU numbers.

## Reproducing

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

mkdir -p data
curl -fL -o data/sift-128-euclidean.hdf5 https://ann-benchmarks.com/sift-128-euclidean.hdf5
curl -fL -o data/fashion-mnist-784-euclidean.hdf5 https://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5

python -m benchmarks.run --dataset clustered --n 10000 --nq 1000 --exact --faiss \
    --ef 10 20 40 80 160 --csv results/clustered-10k.csv
python -m benchmarks.run --hdf5 data/fashion-mnist-784-euclidean.hdf5 --n 0 --nq 1000 --exact --faiss \
    --index data/fashion-mnist.npz --ef 10 20 40 80 160 320 --csv results/fashion-mnist.csv
python -m benchmarks.run --hdf5 data/sift-128-euclidean.hdf5 --n 0 --nq 1000 --exact --faiss \
    --index data/sift-1m.npz --ef 10 20 40 80 160 320 --csv results/sift-1m.csv

python -m benchmarks.plot results/sift-1m.csv -o results/sift-1m.png --title "SIFT-1M, 1M x 128"
```

The SIFT-1M build takes about 22 minutes on the machine above. `--index` saves it for later runs.

The Discovery GPU numbers came from Slurm job 15305458. On a CUDA machine:

```bash
pip install -r requirements-gpu.txt
pytest
python -m benchmarks.run --hdf5 data/sift-128-euclidean.hdf5 --n 0 --nq 10000 \
    --index data/sift-1m.npz --faiss --gpu --csv results/sift-1m-gpu.csv
python -m benchmarks.plot results/sift-1m-gpu.csv -o results/sift-1m-gpu.png --title "SIFT-1M, Discovery GPU"
```
