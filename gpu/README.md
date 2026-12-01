# GPU port

Kernels for plan item 4. Each one runs on CUDA when a device is available and
falls back to NumPy otherwise. The CUDA top-k and layer-0 kernels take `k` and
`ef` up to 256.

- K1: batched squared L2, in `l2_distance.cu` and `l2.py`.
- K2: per-query top-k, in `topk_select.cu` and `topk.py`. Ties keep the smaller index.
- K3: batched layer-0 HNSW beam search, in `layer0_search.cu` and `layer0.py`.
  Layers above 0 stay on the CPU. The NumPy beam matches `HNSW.search_batch`.
  Each query thread needs about 9 bytes of GPU scratch per database vector, so
  large query batches are split into launches of at most `CUDA_SCRATCH_BYTES`
  (256 MB) each.

```python
from gpu.l2 import pairwise_squared_l2
from gpu.topk import topk_indices
from gpu.layer0 import search_batch

dists = pairwise_squared_l2(queries, data)  # squared L2, same values as HNSW._dist
ids = topk_indices(dists, k=10)             # exact k-NN ids from that matrix
approx = search_batch(index, queries, k=10, ef=50)
```
