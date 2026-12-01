"""CUDA port of search primitives. K1 (batched L2) is in ``l2``."""

from gpu.l2 import cuda_available, pairwise_squared_l2

__all__ = ["cuda_available", "pairwise_squared_l2"]
