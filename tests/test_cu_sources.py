"""Compile the real .cu files with a host compiler and run them against NumPy.

The Numba kernels are a separate transcription, so without this nothing on a
machine without CUDA would notice a mistake in the .cu sources.
"""
import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gpu import l2, layer0, topk
from gpu.layer0 import GraphSearcher, layer0_csr
from vecstore.hnsw import HNSW

CXX = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
SHIM = Path(__file__).with_name("cuda_host_shim.h")
pytestmark = pytest.mark.skipif(CXX is None, reason="no C++ compiler")


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    out = tmp_path_factory.mktemp("cu")

    def build(source):
        lib = out / (source.stem + ".so")
        subprocess.run(
            [CXX, "-std=c++14", "-O1", "-Wall", "-Werror", "-fPIC", "-shared",
             "-include", str(SHIM), "-x", "c++", str(source), "-o", str(lib)],
            check=True, capture_output=True, text=True,
        )
        return ctypes.CDLL(str(lib))

    return {m: build(m.KERNEL_SOURCE) for m in (l2, topk, layer0)}


def _launch(lib, name, blocks, threads, *args):
    """Run a kernel over a (x, y) grid. Arrays go by pointer, ints as C int."""
    fn = getattr(lib, name)
    fn.restype = None
    cargs = [
        a.ctypes.data_as(ctypes.c_void_p) if isinstance(a, np.ndarray) else a for a in args
    ]
    for by in range(blocks[1]):
        for bx in range(blocks[0]):
            for ty in range(threads[1]):
                for tx in range(threads[0]):
                    lib.set_thread(bx, by, tx, ty, *threads)
                    fn(*cargs)


def test_l2_kernel(compiled):
    rng = np.random.default_rng(0)
    queries = rng.standard_normal((5, 9)).astype(np.float32)
    data = rng.standard_normal((37, 9)).astype(np.float32)
    out = np.full((5, 37), -1, dtype=np.float32)
    _launch(compiled[l2], "batched_squared_l2", (3, 1), (16, 16), queries, data, out, 5, 37, 9)
    np.testing.assert_allclose(out, l2.pairwise_squared_l2(queries, data, "numpy"), rtol=1e-5)


@pytest.mark.parametrize("k", [1, 4, 30])
def test_topk_kernel(compiled, k):
    rng = np.random.default_rng(1)
    dist = rng.integers(0, 12, (6, 30)).astype(np.float32)  # lots of ties
    dist[1, ::3] = np.inf
    dist[2, 1::2] = np.nan
    dist[3] = np.nan
    out = np.empty((6, k), dtype=np.int32)
    _launch(compiled[topk], "per_query_topk", (1, 1), (128, 1), dist, out, 6, 30, k)
    np.testing.assert_array_equal(out, topk.topk_indices(dist, k, "numpy"))


def _run_layer0(lib, index, queries, ef, cap):
    searcher = GraphSearcher(index, backend="numpy")
    offsets, neighbors = layer0_csr(index)
    entries = searcher._descend(queries)
    nq, n = len(queries), len(index)
    words = (n + 31) // 32
    visited = np.full((nq, words), 0xFFFFFFFF, dtype=np.uint32)  # stale scratch
    out = np.empty((nq, ef), dtype=np.int32)
    cells = nq * words
    _launch(lib, "clear_visited", ((cells + 127) // 128, 1), (128, 1),
            visited, ctypes.c_longlong(cells))
    assert not visited.any()
    _launch(lib, "layer0_beam", ((nq + 127) // 128, 1), (128, 1),
            queries, index.data, offsets, neighbors, entries, out, visited,
            np.empty((nq, cap), np.float32), np.empty((nq, cap), np.int32),
            np.empty(nq, np.int32),
            np.empty((nq, ef + 1), np.float32), np.empty((nq, ef + 1), np.int32),
            np.empty(nq, np.int32),
            nq, n, index.dim, ef, cap)
    want = searcher.search_batch(queries, ef, ef)
    return out, want


def _integer_index(high, n=1500, dim=8, nq=150):
    # Integer coordinates make float32 distances exact, so fma and einsum agree.
    rng = np.random.default_rng(2)
    pts = rng.integers(0, high, (n + nq, dim)).astype(np.float32)
    index = HNSW(dim=dim, M=6, ef_construction=40)
    index.add(pts[:n])
    return index, pts[n:]


@pytest.mark.parametrize("ef", [1, 10, 64, 256])
def test_layer0_kernel(compiled, ef):
    index, queries = _integer_index(high=5)
    out, want = _run_layer0(compiled[layer0], index, queries, ef, layer0._cand_cap(len(index), ef))
    np.testing.assert_array_equal(out, want)


def test_layer0_kernel_compacts_candidates(compiled):
    # Coordinates up to 1000 give almost no exact ties, so even the smallest
    # candidate heap has to return exactly what the unbounded one does.
    index, queries = _integer_index(high=1000)
    for ef in (4, 20):
        out, want = _run_layer0(compiled[layer0], index, queries, ef, cap=ef + 1)
        np.testing.assert_array_equal(out, want)


def test_layer0_kernel_survives_all_ties(compiled):
    # Every distance ties: the heap can only be emptied by dropping ties.
    index = HNSW(dim=4, M=6, ef_construction=40)
    index.add(np.ones((200, 4), dtype=np.float32))
    out, _ = _run_layer0(compiled[layer0], index, np.ones((3, 4), np.float32), ef=8, cap=9)
    assert (out >= 0).all() and all(len(set(row)) == 8 for row in out.tolist())


def test_layer0_kernel_fewer_nodes_than_ef(compiled):
    index, queries = _integer_index(high=5, n=3, nq=2)
    out, want = _run_layer0(compiled[layer0], index, queries, 10, layer0._cand_cap(3, 10))
    np.testing.assert_array_equal(out, want)
    assert (out[:, 3:] == -1).all()
