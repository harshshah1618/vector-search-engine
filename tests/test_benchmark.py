import numpy as np
import pytest

from benchmarks import plot
from benchmarks.recall import recall_at_k
from benchmarks.run import build_ours, main
from gpu.l2 import CUDA_SIMULATED, cuda_available

SMALL = ["--n", "500", "--nq", "20", "--dim", "8", "--ef", "10", "50"]


def test_benchmark_runs(tmp_path):
    out = tmp_path / "res" / "res.csv"
    rows = main([*SMALL, "--exact", "--csv", str(out)])
    assert [r[0] for r in rows] == ["exact-numpy", "hnsw-numpy", "hnsw-numpy"]
    assert rows[0][2] == 1.0
    assert rows[-1][2] > 0.8
    assert all(p50 <= p95 for *_, p50, p95 in rows)
    assert out.read_text().startswith("method,ef,recall@10,qps,build_s,p50_ms,p95_ms")

    png = tmp_path / "res.png"
    plot.main([str(out), "-o", str(png), "--title", "test"])
    assert png.read_bytes().startswith(b"\x89PNG")


def test_index_is_reused_and_checked(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.standard_normal((300, 8)).astype(np.float32)
    path = tmp_path / "sub" / "index.npz"
    index, build = build_ours(data, 8, 40, path=path)
    again, build_again = build_ours(data, 8, 40, path=path)
    assert again.graph == index.graph and build_again == build
    with pytest.raises(ValueError, match="was built with"):
        build_ours(data, 8, 50, path=path)
    with pytest.raises(ValueError, match="different vectors"):
        build_ours(data + 1, 8, 40, path=path)


def test_recall_ignores_padding():
    truth = np.array([[1, 2, 3, 4]])
    assert recall_at_k(np.array([[1, 2, -1, -1]]), truth, 4) == 0.5


@pytest.mark.skipif(not cuda_available(), reason="no CUDA device")
def test_gpu_rows():
    rows = main(["--n", "200", "--nq", "4", "--dim", "8", "--ef", "20", "--gpu"])
    tag = "cudasim" if CUDA_SIMULATED else "cuda"
    assert [r[0] for r in rows] == ["hnsw-numpy", f"exact-{tag}", f"hnsw-{tag}"]
    assert rows[1][2] == 1.0
    assert rows[2][2] == pytest.approx(rows[0][2], abs=0.05)


@pytest.mark.skipif(cuda_available(), reason="needs a machine without CUDA")
def test_gpu_flag_fails_without_cuda():
    with pytest.raises(RuntimeError, match="CUDA"):
        main([*SMALL, "--gpu"])
