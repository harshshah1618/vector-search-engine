# vector-search-engine

Scientific computing final project: an HNSW approximate-nearest-neighbor index built from scratch in NumPy, benchmarked against FAISS, then ported to CUDA for batched GPU search.

Based on [Sparshg3011/vector-search-engine](https://github.com/Sparshg3011/vector-search-engine) (MIT).

## Plan

1. Exact (brute-force) k-NN baseline in NumPy
2. HNSW index: insertion, neighbor-selection heuristic, layered search
3. Benchmarks vs FAISS on SIFT-1M and Fashion-MNIST (recall@10 vs latency)
4. CUDA port: distance kernel, top-k selection, batched layer-0 search
5. Results and write-up

## Usage

```bash
pip install -r requirements.txt
pytest

# recall@10 vs queries/sec on synthetic data, with FAISS alongside
python -m benchmarks.run --dataset clustered --n 10000 --faiss

# ann-benchmarks datasets (train/test hdf5), e.g. Fashion-MNIST
python -m benchmarks.run --hdf5 data/fashion-mnist-784-euclidean.hdf5 --n 20000 --faiss --csv results.csv

# full train split; the built index is saved and reused, then the csv is plotted
python -m benchmarks.run --hdf5 data/sift-128-euclidean.hdf5 --n 0 --nq 1000 --index data/sift-1m.npz --faiss --csv results/sift-1m.csv
python -m benchmarks.plot results/sift-1m.csv -o results/sift-1m.png --title SIFT-1M

# add the CUDA kernels to the comparison (needs a CUDA device)
pip install -r requirements-gpu.txt
python -m benchmarks.run --n 10000 --gpu
```

```python
from vecstore.hnsw import HNSW

index = HNSW(dim=128, M=16, ef_construction=100)
index.add(vectors)                       # (n, 128) float array
ids = index.search(query, k=10, ef=50)   # ids of the 10 nearest vectors
index.save("index.npz")                  # HNSW.load("index.npz") restores it
```

Ground truth is recomputed with the brute-force baseline, so `--n` can subsample a big dataset.

## Results

SIFT-1M, M=16, ef_construction=100, one CPU thread:

| ef | recall@10 (ours) | qps (ours) | recall@10 (FAISS) | qps (FAISS) |
|---:|---:|---:|---:|---:|
| 10 | 0.707 | 5,970 | 0.685 | 60.9k |
| 40 | 0.921 | 2,575 | 0.909 | 22.4k |
| 160 | 0.992 | 801 | 0.989 | 6,055 |

Recall is on par with FAISS, and search is about 6x slower at matched recall around 0.97 to 0.99.
[RESULTS.md](RESULTS.md) has Fashion-MNIST, latency, build times and plots.

The CUDA kernels in [gpu/](gpu/README.md) pass their tests in simulation but have not
been run on a physical GPU yet, so there are no GPU timings.

## Team

- harshshah1618
- Sparshg3011
- RohanDisa
