"""Plot recall against throughput and latency from a benchmarks.run csv.

Example:
    python -m benchmarks.plot results/sift-1m.csv -o results/sift-1m.png --title "SIFT-1M"
"""
import argparse
import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Color and marker follow the method, so it looks the same in every figure.
STYLE = {
    "hnsw-numpy": ("#2a78d6", "o", "Ours (NumPy)"),
    "faiss-hnsw": ("#eb6834", "s", "FAISS HNSW"),
    "hnsw-cuda": ("#1baf7a", "^", "Ours (CUDA)"),
    "exact-numpy": ("#52514e", "D", "Brute force (NumPy)"),
    "exact-cuda": ("#0b0b0b", "v", "Brute force (CUDA)"),
}
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def read(path):
    """{method: [(ef, recall, qps, p50 ms), ...]} sorted by ef, plus the recall column name."""
    series = defaultdict(list)
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        recall = next(c for c in reader.fieldnames if c.startswith("recall@"))
        for row in reader:
            if row["method"] in STYLE:
                series[row["method"]].append(
                    (int(row["ef"]), float(row[recall]), float(row["qps"]), float(row["p50_ms"]))
                )
    return {m: sorted(rows) for m, rows in series.items()}, recall


def plot(path, out, title):
    series, recall = read(path)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), facecolor=SURFACE)
    panels = [(2, "Queries per second (higher is better)"), (3, "Median latency, ms (lower is better)")]
    for ax, (column, label) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        top_ef = 0
        for method in STYLE:
            rows = series.get(method)
            if not rows:
                continue
            color, marker, name = STYLE[method]
            xs, ys = [r[1] for r in rows], [r[column] for r in rows]
            ax.plot(xs, ys, color=color, marker=marker, linewidth=2, markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=1, label=name, clip_on=False)
            if rows[0][0]:  # exact search has no ef
                ax.annotate(f"ef={rows[0][0]}", (xs[0], ys[0]), textcoords="offset points",
                            xytext=(0, 9), fontsize=8, color=MUTED)
                top_ef = max(top_ef, rows[-1][0])
        ax.set_yscale("log")
        ax.margins(y=0.15)
        ax.set_title(label, fontsize=10, color=INK, loc="left")
        ax.set_xlabel(f"{recall}  (ef grows left to right, up to {top_ef})", color=MUTED)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, which="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle(title, x=0.012, ha="left", fontsize=13, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("csv")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--title", default="")
    args = p.parse_args(argv)
    plot(args.csv, args.out, args.title)


if __name__ == "__main__":
    main()
