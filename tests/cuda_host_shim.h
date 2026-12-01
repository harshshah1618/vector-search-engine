// Lets a host C++ compiler build the .cu kernels, so tests can run them one
// thread at a time without a GPU. The kernels do not use any block-level
// synchronization, so running the threads in sequence is faithful.
#pragma once
#include <math.h>

#define __global__
#define __device__ static inline
#if defined(_MSC_VER)
#error "the shim needs gcc or clang"
#endif

struct Dim3 {
    int x = 0, y = 0, z = 0;
};
static Dim3 blockIdx, threadIdx, blockDim;

// Select the thread that the next kernel call runs as.
extern "C" void set_thread(int block_x, int block_y, int thread_x, int thread_y, int dim_x, int dim_y) {
    blockIdx.x = block_x;
    blockIdx.y = block_y;
    threadIdx.x = thread_x;
    threadIdx.y = thread_y;
    blockDim.x = dim_x;
    blockDim.y = dim_y;
}
