# GPU port

Kernels for plan item 4. Each one runs on CUDA when a device is available and
falls back to NumPy otherwise. The CUDA top-k kernel takes `k` up to 256.

- K1: batched squared L2, in `l2_distance.cu` and `l2.py`.
- K2: per-query top-k, in `topk_select.cu` and `topk.py`. Ties keep the smaller index.
- K3: batched layer-0 HNSW beam search (not started)

```python
from gpu.l2 import pairwise_squared_l2
from gpu.topk import topk_indices

dists = pairwise_squared_l2(queries, data)  # squared L2, same values as HNSW._dist
ids = topk_indices(dists, k=10)             # exact k-NN ids from that matrix
```
