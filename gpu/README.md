# GPU port

Kernels for plan item 4:

- K1: batched squared L2. Implemented in `l2_distance.cu` and `l2.py`.
  `pairwise_squared_l2(queries, data)` returns a `(n_queries, n_vectors)` float32
  matrix. CUDA runs when a device is available; otherwise the NumPy path is used.
- K2: per-query top-k selection (not started)
- K3: batched layer-0 HNSW beam search (not started)

```python
from gpu.l2 import pairwise_squared_l2

dists = pairwise_squared_l2(queries, data)  # squared L2, same values as HNSW._dist
```
