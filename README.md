# vector-search-engine

<p align="center"><img src="assets/hero.png" alt="HNSW search: enter at the sparse top layer and hop closer layer by layer" width="900"></p>

A search engine that finds things by **meaning** instead of by keywords, built from scratch for our scientific computing final project.


## What are we doing?

Modern AI turns almost anything (a photo, a song, a sentence, a product) into a list of numbers called a **vector**. Things that are similar end up with vectors that are close together, so "find me pictures like this one" becomes "find the vectors closest to this vector."

The catch is speed. With a few thousand items you can compare against every one. With millions or billions, which is what photo search, recommendations and chatbots that look things up in documents deal with, checking everything is far too slow.

We build the trick that makes this fast, called **HNSW** (Hierarchical Navigable Small World), from scratch in Python and NumPy. We then measure it against FAISS, the industry-standard library, and write GPU code (CUDA) to run many searches at once.

## How does it work?

Think of finding a house in a city you've never visited. You don't walk past every house. You take a highway to the right region, then main roads to the right neighborhood, then side streets to the right door.

HNSW builds that road network over the data. The top layer has only a few items connected by long links, and each lower layer has more items with shorter links. A search starts at the top, hops to whichever neighbor is closer to what you want, drops down a layer, and repeats. It reaches the answer after looking at a tiny fraction of the data.

The price is that the answer is *approximately* the nearest one. Occasionally the true best match is missed, so the real question is how much speed you get for how little accuracy you give up.

## Why is it interesting?

- **It's behind a lot of everyday tech.** The same idea powers image search, "you might also like" recommendations, and the lookup step that lets AI chatbots search your documents.
- **It's a real tradeoff.** One setting (`ef`) slides between "fast" and "never wrong", and we can measure exactly what each setting costs.
- **We can check ourselves against the real thing.** On SIFT-1M (one million image descriptors), our from-scratch version finds the right neighbors about as often as FAISS does.
- **The speed gap is the fun part.** Our Python version is 4 to 6 times slower than FAISS's optimized C++ at the same accuracy, so we wrote GPU kernels for the distance math, picking the best results, and the layer-0 search, so thousands of queries can run in parallel. On a USC CARC Discovery GPU, a batch of 10,000 queries is faster than single-thread FAISS once `ef` is past 10. One query at a time, launching the kernel costs more than the search.

## What's built

1. Exact (brute-force) k-NN baseline in NumPy, used as the ground truth
2. HNSW index: insertion, neighbor-selection heuristic, layered search, save/load
3. Benchmarks vs FAISS on SIFT-1M and Fashion-MNIST (recall@10 vs speed)
4. CUDA kernels: distance, top-k selection, batched layer-0 search
5. Results and plots in [RESULTS.md](RESULTS.md)

## Usage

```bash
pip install -r requirements.txt
pytest

# recall@10 vs queries/sec on synthetic data, with FAISS alongside
python -m benchmarks.run --dataset clustered --n 10000 --faiss

# ann-benchmarks datasets (train/test hdf5), e.g. Fashion-MNIST
python -m benchmarks.run --hdf5 data/fashion-mnist-784-euclidean.hdf5 --n 20000 --faiss --csv results.csv

# full train split; the built index is saved and reused, then the csv is plotted
python -m benchmarks.run --hdf5 data/sift-128-euclidean.hdf5 --n 0 --nq 1000 --index data/sift-1m.npz --faiss --csv results/sift-1m.csv
python -m benchmarks.plot results/sift-1m.csv -o results/sift-1m.png --title SIFT-1M
python -m benchmarks.plot results/sift-1m-gpu.csv -o results/sift-1m-gpu.png --title "SIFT-1M, Discovery GPU"

# add the CUDA kernels to the comparison (needs a CUDA device)
pip install -r requirements-gpu.txt
python -m benchmarks.run --n 10000 --gpu
```

```python
from vecstore.hnsw import HNSW

index = HNSW(dim=128, M=16, ef_construction=100)
index.add(vectors)                       # (n, 128) float array
ids = index.search(query, k=10, ef=50)   # ids of the 10 nearest vectors
index.save("index.npz")                  # HNSW.load("index.npz") restores it
```

Ground truth is recomputed with the brute-force baseline, so `--n` can subsample a big dataset.

## Results

SIFT-1M, M=16, ef_construction=100, one CPU thread:

| ef | recall@10 (ours) | qps (ours) | recall@10 (FAISS) | qps (FAISS) |
|---:|---:|---:|---:|---:|
| 10 | 0.707 | 5,970 | 0.685 | 60.9k |
| 40 | 0.921 | 2,575 | 0.909 | 22.4k |
| 160 | 0.992 | 801 | 0.989 | 6,055 |

Recall is on par with FAISS, and search is about 6 times slower than FAISS at matched
recall of 0.97 to 0.99. Building the index takes 1,321 s (ours) against 94 s (FAISS).
That table is an Apple M5 with 1,000 queries.
[RESULTS.md](RESULTS.md) has Fashion-MNIST, latency, build times and plots.

Same index settings on a USC CARC Discovery GPU (Slurm job 15305458, `gpu` partition,
node `e21-04`, one GPU from `--gpus-per-task=1`), with 10,000 queries. NumPy and FAISS
in this table are that node's CPU, still one thread, so the qps is not the Apple M5
number above.

![SIFT-1M on a Discovery GPU](results/sift-1m-gpu.png)

| ef | recall@10 (ours) | qps (NumPy) | qps (CUDA) | recall@10 (FAISS) | qps (FAISS) |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.733 | 1,746 | 24.0k | 0.700 | 23.8k |
| 40 | 0.930 | 788 | 17.0k | 0.919 | 9,158 |
| 160 | 0.992 | 252 | 8,083 | 0.989 | 2,797 |

CUDA search has the same recall as our NumPy search at every `ef`. In a batch it is
about the same speed as single-thread FAISS at `ef=10` (24.0k against 23.8k qps) and
about 2.9 times faster at `ef=160`. At recall 0.97 to 0.99 that is 2.5 to 2.9 times
faster than FAISS, and 28 to 32 times faster than our NumPy search. One query at a
time it is 10 to 11 times slower than NumPy (5.8 ms against 0.59 ms at `ef=10`),
because launching the kernel costs more than the walk. Exact CUDA search is 140 qps
at recall 0.999. The index is still built on the CPU: 4,567 s against 227 s for FAISS.
pytest on that node was 64 passed, 1 skipped, 6 warnings, in 51.30s.
[RESULTS.md](RESULTS.md) has every `ef` and the latencies, from
[results/sift-1m-gpu.csv](results/sift-1m-gpu.csv).

## Team

- harshshah1618
- Sparshg3011
- RohanDisa
