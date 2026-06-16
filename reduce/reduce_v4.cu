#include <stdio.h>
#include <cuda_runtime.h>

// 事实上，如果最后一次加载的元素数量不足一个warp（32个线程），
// 我们可以直接在寄存器中进行计算，而不需要将它们写回共享内存
// 于此，我们打表计算

// Q:为什么可以留下最后32个线程进行计算？
// A:warp 内的 32 条线程在硬件上是锁步执行的，用人话来说，它们同步同一条指令。
//这就意味着只要让前 32 个线程一起进入这个函数，它们内部的每一步加法对外都是天然同步的，
// 不存在写后读的风险，也不需要显式同步。
// 此时看到的6次累加就是6次硬件指令

// V_4:寄存器计算优化，打表计算

// Q:为什么要使用volatile关键字？
// A:在CUDA中，volatile关键字告诉编译器不要对这个变量进行优化，确保每次访问这个变量时都直接从内存中读取，而不是使用寄存器中的缓存值。
// 因为这个变量可能会被多个线程同时访问和修改。在这个reduce_v4函数中

__device__ void warpReduce_4(volatile float* sdata, int tid){
    sdata[tid] += sdata[tid + 32]; // 64->32
    sdata[tid] += sdata[tid + 16]; // 32->16
    sdata[tid] += sdata[tid + 8];  // 16->8
    sdata[tid] += sdata[tid + 4];  // 8->4
    sdata[tid] += sdata[tid + 2];  // 4->2
    sdata[tid] += sdata[tid + 1];  // 2->1
}

__global__ void reduce_v4(const float* in, float* out, int N){
    __shared__ float sdata[1024];

    int tid = threadIdx.x;
    int idx = (blockIdx.x * blockDim.x * 2 ) + tid;

    float val1 = (idx < N) ? in[idx] : 0.0f;
    float val2 = (idx + blockDim.x < N) ? in[idx + blockDim.x] : 0.0f;
    sdata[tid] = val1 + val2;
    __syncthreads();

    // 规约化到只有64个线程参与计算
    for(int s = blockDim.x >> 1; s > 32; s >>= 1){
        if (tid < s){
            sdata[tid] += sdata[tid + s];
            __syncthreads();
        }

        // 最后的32个线程进行warp级别的规约
        if (tid < 32){
            warpReduce_4(sdata, tid);
        }

        if (tid == 0){
            atomicAdd(out, sdata[0]);
        }
    }