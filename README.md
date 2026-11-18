# vector-search-engine

Scientific computing final project: an HNSW approximate-nearest-neighbor index built from scratch in NumPy, benchmarked against FAISS, then ported to CUDA for batched GPU search.

Based on [Sparshg3011/vector-search-engine](https://github.com/Sparshg3011/vector-search-engine) (MIT).

## Plan

1. Exact (brute-force) k-NN baseline in NumPy
2. HNSW index: insertion, neighbor-selection heuristic, layered search
3. Benchmarks vs FAISS on SIFT-1M and Fashion-MNIST (recall@10 vs latency)
4. CUDA port: distance kernel, top-k selection, batched layer-0 search
5. Results and write-up

## Team

- harshshah1618
- Sparshg3011
- RohanDisa
