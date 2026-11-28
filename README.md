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
```

```python
from vecstore.hnsw import HNSW

index = HNSW(dim=128, M=16, ef_construction=100)
index.add(vectors)                       # (n, 128) float array
ids = index.search(query, k=10, ef=50)   # ids of the 10 nearest vectors
```

Ground truth is recomputed with the brute-force baseline, so `--n` can subsample a big dataset.

### Early numbers

Clustered synthetic set (10k x 32, 50 blobs), M=16, ef_construction=100, 200 queries, one CPU thread:

| ef | recall@10 (ours) | qps (ours) | recall@10 (FAISS) | qps (FAISS) |
|---:|---:|---:|---:|---:|
| 10 | 0.978 | 6.1k | 0.925 | 189k |
| 40 | 1.000 | 3.2k | 0.999 | 92k |
| 160 | 1.000 | 1.9k | 1.000 | 43k |

Recall is on par with FAISS. Pure Python search is roughly 30x slower per query, and build is about 21s vs 0.3s, which is what the CUDA port is meant to close.

## Team

- harshshah1618
- Sparshg3011
- RohanDisa
