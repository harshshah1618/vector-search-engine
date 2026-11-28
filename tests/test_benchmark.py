from benchmarks.run import main


def test_benchmark_runs(tmp_path):
    out = tmp_path / "res.csv"
    rows = main(["--n", "500", "--nq", "20", "--dim", "8", "--ef", "10", "50", "--csv", str(out)])
    assert len(rows) == 2
    assert rows[-1][2] > 0.8
    assert out.read_text().startswith("method,ef,recall@10")
