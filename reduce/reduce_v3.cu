#include <stdio.h>
#include <cuda_runtime.h>

// 相对于v_2，v_3的优化点在于每个线程加载两个元素进行计算，减少了全局内存访问的次数，从而提高了性能。
// 这只是一个初步的优化，因为这里面只有两个元素的和，其实在加载过程中连续多个元素的和可以在寄存器中进行计算，进一步减少内存访问的次数，提升性能。

// 比如说步长增加到4或8，甚至更多，这样每个线程就可以加载4或8个元素进行计算，进一步减少内存访问的次数，提高性能。

// V_3:数据加载优化
__global__ void reduce_v3(const float* in, float* out, int N){
    __shared__ float sdata[1024];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x * 2 + tid; //注意这个地方变成了2倍的blockDim.x

    float val1 = (idx < N) ? in[idx] : 0.0f;
    float val2 = (idx + blockDim.x < N) ? in[idx + blockDim.x] : 0.0f;
    sdata[tid] = val1 + val2;
    __syncthreads();
    
    for (int step = blockDim.x >> 1; step > 0; step >>= 1) {
        if (tid < step) {
            sdata[tid] += sdata[tid + step];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(out, sdata[0]);
    }
}