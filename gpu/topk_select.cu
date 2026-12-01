// K2: per-query top-k over a row of squared distances.
//
// dist: (n_queries, n_vectors) row-major float32
// out:  (n_queries, k) row-major int32, closest first
//
// Each thread owns one query and insertion-sorts into a k-list.
// Equal distances keep the smaller index. k must be <= K_MAX.

constexpr int K_MAX = 256;

extern "C" __global__ void per_query_topk(
    const float* __restrict__ dist,
    int* __restrict__ out,
    int n_queries,
    int n_vectors,
    int k
) {
    int qi = blockIdx.x * blockDim.x + threadIdx.x;
    if (qi >= n_queries || k > K_MAX) {
        return;
    }

    float best_d[K_MAX];
    int best_i[K_MAX];
    for (int t = 0; t < k; ++t) {
        best_d[t] = 0.f;  // unused while best_i[t] < 0
        best_i[t] = -1;
    }

    const float* row = dist + static_cast<long long>(qi) * n_vectors;
    for (int j = 0; j < n_vectors; ++j) {
        float d = row[j];
        // Most entries are no better than the current k-th: skip the scan.
        if (best_i[k - 1] >= 0 && d >= best_d[k - 1]) {
            continue;
        }
        int pos = k;
        for (int t = 0; t < k; ++t) {
            // Empty slots always lose and NaN sorts last, like a stable
            // argsort. j only grows, so a strict < keeps equal distances in
            // index order.
            bool better = best_i[t] < 0 || d < best_d[t] || (best_d[t] != best_d[t] && d == d);
            if (better) {
                pos = t;
                break;
            }
        }
        if (pos == k) {
            continue;
        }
        for (int t = k - 1; t > pos; --t) {
            best_d[t] = best_d[t - 1];
            best_i[t] = best_i[t - 1];
        }
        best_d[pos] = d;
        best_i[pos] = j;
    }

    int* dst = out + static_cast<long long>(qi) * k;
    for (int t = 0; t < k; ++t) {
        dst[t] = best_i[t];
    }
}
