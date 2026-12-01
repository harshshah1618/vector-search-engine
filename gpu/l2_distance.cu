// K1: batched squared L2 between every query and every database vector.
//
// queries: (n_queries, dim) row-major float32
// data:    (n_vectors, dim) row-major float32
// out:     (n_queries, n_vectors) row-major float32
//
// One thread writes one output element. The inner loop is the same
// sum of squared differences used by vecstore.hnsw.HNSW._dist.

extern "C" __global__ void batched_squared_l2(
    const float* __restrict__ queries,
    const float* __restrict__ data,
    float* __restrict__ out,
    int n_queries,
    int n_vectors,
    int dim
) {
    int ni = blockIdx.x * blockDim.x + threadIdx.x;
    int qi = blockIdx.y * blockDim.y + threadIdx.y;
    if (qi >= n_queries || ni >= n_vectors) {
        return;
    }

    const float* q = queries + static_cast<long long>(qi) * dim;
    const float* x = data + static_cast<long long>(ni) * dim;
    float acc = 0.f;
    for (int d = 0; d < dim; ++d) {
        float diff = q[d] - x[d];
        acc = fmaf(diff, diff, acc);
    }
    out[static_cast<long long>(qi) * n_vectors + ni] = acc;
}
