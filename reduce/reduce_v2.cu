#include <stdio.h>
#include <cuda_runtime.h>

// 相对于v_1，v_2的优化点在于解决了v1中bank conflict的问题， 将计算的基数变成了前面的32位。
// 原本的访存是每隔32位进行一次访问，当步长增加到16,32时候，这个时候几乎就是串行访问，效率及其底下。
//V_2:优化内存访问
__global__ void reduce_v2(const float* in, float* out, int N){

    __shared__ float sdata[1024];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    // 每个线程处理两个元素，减少全局内存访问次数，就是让增加的基数是前32位
    sdata[tid] = (idx < N) ? in[idx] : 0.0f;
    __syncthreads();

    for (int step = blockDim.x >> 1; step > 0; step >>= 1) { 
        if (tid < step) {
            sdata[tid] += sdata[tid + step];
        }
        __syncthreads();
    }
}
