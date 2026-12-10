# GPU port

Kernels for plan item 4. Each one runs on CUDA when a device is available and
falls back to NumPy otherwise. The CUDA top-k and layer-0 kernels take `k` and
`ef` up to 256.

- K1: batched squared L2, in `l2_distance.cu` and `l2.py`.
- K2: per-query top-k, in `topk_select.cu` and `topk.py`. Ties keep the smaller index.
- K3: batched layer-0 HNSW beam search, in `layer0_search.cu` and `layer0.py`.
  Layers above 0 stay on the CPU, as a greedy descent vectorized over all
  queries. The NumPy beam matches `HNSW.search_batch` exactly.

`exact.py` chains K1 and K2 on the device into exact k-NN.

```python
from gpu import ExactSearcher, GraphSearcher, pairwise_squared_l2, topk_indices

dists = pairwise_squared_l2(queries, data)  # squared L2, same values as HNSW._dist
ids = topk_indices(dists, k=10)             # exact k-NN ids from that matrix

exact = ExactSearcher(data)                 # same, without copying the matrix to the host
ids = exact.search_batch(queries, k=10)

graph = GraphSearcher(index)                # uploads the graph once, reuse it across batches
approx = graph.search_batch(queries, k=10, ef=50)
```

A `GraphSearcher` is a snapshot: make a new one after adding to the index.

## Memory

K3 keeps one visited bit per database vector and a candidate heap of
`max(4 * ef, 64)` slots for each query. A batch is split into launches of at most
`CUDA_SCRATCH_BYTES` (256 MB). At 1M vectors and `ef=100` that is about 2,000
queries per launch.

The bounded candidate heap does not change results. When it fills up, candidates
farther than the current worst of the beam are dropped, and popping one of those
would have ended the search anyway. The one exception is more than `3 * ef`
candidates at exactly the same distance (for instance thousands of duplicate
vectors), where some ties are dropped.

## Checking the kernels

| What | How | Needs |
|---|---|---|
| NumPy paths | `pytest` | nothing |
| `.cu` sources | `pytest tests/test_cu_sources.py` builds them with the host compiler through `tests/cuda_host_shim.h` and runs every thread | a C++ compiler |
| Numba kernels, simulated | `NUMBA_ENABLE_CUDASIM=1 pytest` | `requirements-gpu.txt` |
| Numba kernels, real | `pytest` (the CUDA tests stop being skipped) | a CUDA device and `requirements-gpu.txt` |

The first three have been run. The kernels have also been run on a USC CARC
Discovery GPU: Slurm job 15305458, `gpu` partition, node `e21-04`, one GPU
(`--gpus-per-task=1`). pytest was 64 passed, 1 skipped, 6 warnings, in 51.30s.
The skip is `test_gpu_flag_fails_without_cuda`, which only runs when there is no
CUDA device. The warnings are Numba low-occupancy warnings on the small test grids.

SIFT-1M from that job (1,000,000 x 128, 10,000 queries, k=10) is in
[results/sift-1m-gpu.csv](../results/sift-1m-gpu.csv), plotted in
[results/sift-1m-gpu.png](../results/sift-1m-gpu.png), and written up in
[RESULTS.md](../RESULTS.md). To reproduce it on a CUDA machine:

```bash
pip install -r requirements-gpu.txt
pytest
python -m benchmarks.run --hdf5 data/sift-128-euclidean.hdf5 --n 0 --nq 10000 \
    --index data/sift-1m.npz --faiss --gpu --csv results/sift-1m-gpu.csv
python -m benchmarks.plot results/sift-1m-gpu.csv -o results/sift-1m-gpu.png --title "SIFT-1M, Discovery GPU"
```

Copying `data/sift-1m.npz` and `data/sift-1m.npz.json` over skips the index build.
The build time recorded for our index in that csv is 4,567 s.

Known limit: K2 uses one thread per query. Exact search on 1M vectors fits only
67 queries per launch, so it leaves most of a GPU idle. On the Discovery run that
was 140 qps, and 257 ms for a single query.
