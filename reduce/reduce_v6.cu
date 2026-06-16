#include <stdio.h>
#include <cuda_runtime.h>

// V_6:Grip Loop优化
// Grip Loop是干什么的？
// 与其开大量的线程让他们只算一次，不如让每个线程算多次，这样就可以减少线程的数量，降低线程调度的开销，同时也可以更好地利用寄存器和共享内存，提高性能。

template <unsigned int blockSize>
__device__ void warpReduce_v6(volatile float* sdata, int tid) {
    if (blockSize >= 64) sdata[tid] += sdata[tid + 32];
    if (blockSize >= 32) sdata[tid] += sdata[tid + 16];
    if (blockSize >= 16) sdata[tid] += sdata[tid + 8];
    if (blockSize >= 8) sdata[tid] += sdata[tid + 4];
    if (blockSize >= 4) sdata[tid] += sdata[tid + 2];
    if (blockSize >= 2) sdata[tid] += sdata[tid + 1];
}

template <unsigned int blockSize>
__global__ void reduce_v6(const float* in, float* out, int N){
    __shared__ float sdata[blockSize];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x * 2 + tid;
    int gridSize = blockSize * 2 * gridDim.x;

    float sum = 0.0f;

    // Grip Loop
    // 原理是每个线程在第一次迭代中处理一个元素，在第二次迭代中处理另一个元素，
    // 以此类推，直到处理完所有分配给它的元素。
    while (idx < N){
        sum += in[idx];
        if (idx + blockSize < N){
            sum += in[idx + blockSize];
        }
        idx += gridSize;
    }

    sdata[tid] = sum;
    __syncthreads();

    // 树形规约
    if (blockSize >= 512) { if (tid < 256) smem[tid] += smem[tid + 256]; __syncthreads(); }
    if (blockSize >= 256) { if (tid < 128) smem[tid] += smem[tid + 128]; __syncthreads(); }
    if (blockSize >= 128) { if (tid < 64)  smem[tid] += smem[tid + 64];  __syncthreads(); }

    if (tid < 32) warpReduce_v6<blockSize>(sdata, tid);

    if (tid == 0) atomicAdd(out, sdata[0]);
}

