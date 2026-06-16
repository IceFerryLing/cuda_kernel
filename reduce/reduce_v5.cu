#include <stdio.h>
#include <cuda_runtime.h>

// V_5:模版+编译器常量展开
// 核心做法就是：在编译时确定块大小，避免运行时分支判断，利用编译器的常量展开优化性能。
// 此时就没有循环，条件跳转，控制指令

// 零开销抽象
// 模板把可配置性与性能这两个看似矛盾的事情联系在了一起，
// 你可以为任何blockSize生成专属的优化版本，但是运行时却没有任何额外开销。

template <unsigned int blockSize>
__device__ void warpReduce_v5(volatile float* sdata, unsigned int tid) {
    if (blockSize >= 64) sdata[tid] += sdata[tid + 32];
    if (blockSize >= 32) sdata[tid] += sdata[tid + 16];
    if (blockSize >= 16) sdata[tid] += sdata[tid + 8];
    if (blockSize >= 8) sdata[tid] += sdata[tid + 4];
    if (blockSize >= 4) sdata[tid] += sdata[tid + 2];
    if (blockSize >= 2) sdata[tid] += sdata[tid + 1];
}

template <unsigned int blockSize>
__global__ void reduce_v5(const float* in, float* out, int N){
    __shared__ float sdata[blockSize];

    int tid = threadIdx.x;
    int idx = (blockIdx.x * blockDim.x * 2) + tid;

    float val1 = (idx < N) ? in[idx] : 0.0f;
    float val2 = (idx + blockDim.x < N) ? in[idx + blockDim.x] : 0.0f;

    sdata[tid] = val1 + val2;
    __syncthreads();

    if (blockSize >= 512) { if (tid < 256) sdata[tid] += sdata[tid + 256]; __syncthreads(); }
    if (blockSize >= 256) { if (tid < 128) sdata[tid] += sdata[tid + 128]; __syncthreads(); }
    if (blockSize >= 128) { if (tid < 64) sdata[tid] += sdata[tid + 64]; __syncthreads(); }

    if (tid < 32) warpReduce_v5<blockSize>(sdata, tid);

    if (tid == 0) atomicAdd(out, sdata[0]);
}

// Q:为什么要模版？
// A:模版的好处在于它允许我们在编译时生成针对不同块大小的专门优化版本的核函数，
// 而不需要在运行时进行条件判断。这种方式可以利用编译器的常量展开优化性能，从而提高效率。