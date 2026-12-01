// K3: batched layer-0 HNSW beam search.
//
// One thread handles one query and runs the same loop as HNSW._search_layer
// on the layer-0 CSR graph. Upper layers stay on the host; this kernel is
// the wide base layer.
//
// The result beam holds ef + 1 pairs (a full beam pushes one extra node and
// pops it back to ef), with ef <= K_MAX. Heap ordering matches gpu/heap.py,
// including the (-distance, id) beam whose root is the worst kept neighbor.
//
// The candidate heap has cand_cap > ef slots. When it fills up, candidates
// farther than the beam's worst are dropped: the beam only shrinks, so popping
// one of those would end the search anyway. At most ef pushed nodes can be
// strictly closer than the beam's worst, so if exact ties still fill the heap
// they are dropped too. Only that last case can differ from the unbounded heap.
//
// visited is a bitmap of (n_vectors + 31) / 32 words per query, cleared by
// clear_visited before each launch.

#include <stdint.h>

constexpr int K_MAX = 256;

__device__ float squared_l2(const float* q, const float* x, int dim) {
    float acc = 0.f;
    for (int d = 0; d < dim; ++d) {
        float diff = q[d] - x[d];
        acc = fmaf(diff, diff, acc);
    }
    return acc;
}

__device__ bool less_key(float d1, int i1, float d2, int i2, bool negated) {
    if (negated) {
        if (d1 != d2) return d1 > d2;
        return i1 < i2;
    }
    if (d1 != d2) return d1 < d2;
    return i1 < i2;
}

__device__ void siftdown(float* ds, int* ids, int startpos, int pos, bool negated) {
    float nd = ds[pos];
    int ni = ids[pos];
    while (pos > startpos) {
        int parent = (pos - 1) >> 1;
        if (less_key(nd, ni, ds[parent], ids[parent], negated)) {
            ds[pos] = ds[parent];
            ids[pos] = ids[parent];
            pos = parent;
        } else {
            break;
        }
    }
    ds[pos] = nd;
    ids[pos] = ni;
}

__device__ void siftup(float* ds, int* ids, int size, int pos, bool negated) {
    int startpos = pos;
    float nd = ds[pos];
    int ni = ids[pos];
    int child = 2 * pos + 1;
    while (child < size) {
        int right = child + 1;
        if (right < size && !less_key(ds[child], ids[child], ds[right], ids[right], negated)) {
            child = right;
        }
        ds[pos] = ds[child];
        ids[pos] = ids[child];
        pos = child;
        child = 2 * pos + 1;
    }
    ds[pos] = nd;
    ids[pos] = ni;
    siftdown(ds, ids, startpos, pos, negated);
}

__device__ void heappush(float* ds, int* ids, int* size, float dist, int idx, bool negated) {
    int pos = *size;
    ds[pos] = dist;
    ids[pos] = idx;
    *size = pos + 1;
    siftdown(ds, ids, 0, pos, negated);
}

__device__ void heappop(float* ds, int* ids, int* size, float* od, int* oi, bool negated) {
    *od = ds[0];
    *oi = ids[0];
    int last = *size - 1;
    *size = last;
    if (last > 0) {
        ds[0] = ds[last];
        ids[0] = ids[last];
        siftup(ds, ids, last, 0, negated);
    }
}

// Drop candidates that can no longer be expanded, then restore the heap.
// keep_ties says whether candidates exactly at the bound survive.
__device__ void compact(float* ds, int* ids, int* size, float bound, bool keep_ties) {
    int kept = 0;
    for (int i = 0; i < *size; ++i) {
        if (ds[i] < bound || (keep_ties && ds[i] == bound)) {
            ds[kept] = ds[i];
            ids[kept] = ids[i];
            ++kept;
        }
    }
    *size = kept;
    for (int i = kept / 2 - 1; i >= 0; --i) {
        siftup(ds, ids, kept, i, false);
    }
}

// Launch with at least n_words total threads, n_words = rows * words per row.
extern "C" __global__ void clear_visited(uint32_t* __restrict__ visited, long long n_words) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_words) {
        visited[i] = 0;
    }
}

extern "C" __global__ void layer0_beam(
    const float* __restrict__ queries,
    const float* __restrict__ data,
    const int* __restrict__ offsets,
    const int* __restrict__ neighbors,
    const int* __restrict__ entries,
    int* __restrict__ out,
    uint32_t* __restrict__ visited,
    float* __restrict__ cand_d,
    int* __restrict__ cand_i,
    int* __restrict__ cand_size,
    float* __restrict__ best_d,
    int* __restrict__ best_i,
    int* __restrict__ best_size,
    int n_queries,
    int n_vectors,
    int dim,
    int ef,
    int cand_cap
) {
    int qi = blockIdx.x * blockDim.x + threadIdx.x;
    if (qi >= n_queries || ef > K_MAX || cand_cap <= ef) {
        return;
    }

    const float* q = queries + static_cast<long long>(qi) * dim;
    float* cd = cand_d + static_cast<long long>(qi) * cand_cap;
    int* ci = cand_i + static_cast<long long>(qi) * cand_cap;
    float* bd = best_d + static_cast<long long>(qi) * (ef + 1);
    int* bi = best_i + static_cast<long long>(qi) * (ef + 1);
    uint32_t* seen = visited + static_cast<long long>(qi) * ((n_vectors + 31) / 32);

    int entry = entries[qi];
    float d0 = squared_l2(q, data + static_cast<long long>(entry) * dim, dim);
    cand_size[qi] = 0;
    best_size[qi] = 0;
    heappush(cd, ci, cand_size + qi, d0, entry, false);
    heappush(bd, bi, best_size + qi, d0, entry, true);
    seen[entry >> 5] |= 1u << (entry & 31);

    while (cand_size[qi] > 0) {
        float d;
        int c;
        heappop(cd, ci, cand_size + qi, &d, &c, false);
        if (d > bd[0]) {
            break;
        }
        for (int e = offsets[c]; e < offsets[c + 1]; ++e) {
            int nbr = neighbors[e];
            uint32_t bit = 1u << (nbr & 31);
            if (seen[nbr >> 5] & bit) {
                continue;
            }
            seen[nbr >> 5] |= bit;
            float dn = squared_l2(q, data + static_cast<long long>(nbr) * dim, dim);
            if (best_size[qi] < ef || dn < bd[0]) {
                if (cand_size[qi] == cand_cap) {
                    compact(cd, ci, cand_size + qi, bd[0], true);
                    if (cand_size[qi] == cand_cap) {
                        compact(cd, ci, cand_size + qi, bd[0], false);
                    }
                }
                heappush(cd, ci, cand_size + qi, dn, nbr, false);
                heappush(bd, bi, best_size + qi, dn, nbr, true);
                if (best_size[qi] > ef) {
                    float dropped_d;
                    int dropped_i;
                    heappop(bd, bi, best_size + qi, &dropped_d, &dropped_i, true);
                }
            }
        }
    }

    int count = best_size[qi];
    for (int i = 1; i < count; ++i) {
        float kd = bd[i];
        int ki = bi[i];
        int j = i;
        while (j > 0 && less_key(kd, ki, bd[j - 1], bi[j - 1], false)) {
            bd[j] = bd[j - 1];
            bi[j] = bi[j - 1];
            --j;
        }
        bd[j] = kd;
        bi[j] = ki;
    }
    int* dst = out + static_cast<long long>(qi) * ef;
    int t = 0;
    for (; t < count && t < ef; ++t) {
        dst[t] = bi[t];
    }
    for (; t < ef; ++t) {
        dst[t] = -1;
    }
}
