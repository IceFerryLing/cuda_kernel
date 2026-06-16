#include <cuda_runtime.h>
#include <stdio.h>

// 为什么要用共享内存？
// 共享内存是每个线程块内所有线程共享的高速内存，它比全局内存更快，适合用于线程之间的数据交换和临时存储。
// 在这个reduce_v0函数中，我们使用共享内存来存储每个线程块内的部分和，避免了频繁访问全局内存，从而提高了性能。

// 为什么要使用原子操作？
// 在这个reduce_v0函数中，多个线程可能会同时尝试将它们的部分和写回全局内存中的结果变量
// 如果不使用原子操作，可能会导致数据竞争，从而产生错误的结果。

// V_0:交错寻址
__global__ void reduce_v0(const float* in, float* out, int N){
    __shared__ float sdata[1024];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    sdata[tid] = (tid < N) ? in[tid] : 0.0f;
    __syncthreads(); 
    
    for (int step = 1; step < blockDim.x; step *= 2){
        if (tid % (2 * step) == 0){
            // 取模部分可以优化
            sdata[tid] += sdata[tid + step];
        }
        __syncthreads();
    }
    // 将结果写回全局内存，使用原子操作确保线程安全
    if (tid == 0) {
        atomicAdd(out, sdata[0]);
    }
}



