#include <stdio.h>
#include <cuda_runtime.h>

template <unsigned int blockSize>
__device__ void warpReduce_v7(volatile float* sdata, int tid) {
    if (blockSize >= 64) sdata[tid] += sdata[tid + 32];
    if (blockSize >= 32) sdata[tid] += sdata[tid + 16];
    if (blockSize >= 16) sdata[tid] += sdata[tid + 8];
    if (blockSize >= 8) sdata[tid] += sdata[tid + 4];
    if (blockSize >= 4) sdata[tid] += sdata[tid + 2];
    if (blockSize >= 2) sdata[tid] += sdata[tid + 1];
}

// V_7:使用float4进行数据加载优化

// restrict关键字告诉编译器指针所指向的数据在函数执行期间不会被其他指针修改，这样编译器可以进行更 aggressive 的优化，因为它知道数据的访问模式不会发生变化。 

template <unsigned int blockSize, unsigned int elemsPerThread = 8>
__global__ void reduce_v7(const float* __restrict__ in, float* __restrict__ out, int N){
    __shared__ float sdata[blockSize];

    int tid = threadIdx.x;
    
    const float4* in4 = reinterpret_cast<const float4*>(in);
    int n_vec = N / 4;

    int idx = blockIdx.x * blockSize + tid;
    int grid_stride = blockSize * gridDim.x;

    float sum = 0.0f;

    for (int i = idx; i < n_vec; i += grid_stride) {
        float4 val4 = in4[i];
        sum += val4.x + val4.y + val4.z + val4.w;
    }

    // 处理剩余的元素
    if (idx == 0){
        for (int i = n_vec * 4; i < N; i++) {
            atomicAdd(out, in[i]);
        }
    }

    sdata[tid] = sum;
    __syncthreads();

    // 进行块内归约
    if (blockSize >= 512) { if (tid < 256) sdata[tid] += sdata[tid + 256]; __syncthreads(); }
    if (blockSize >= 256) { if (tid < 128) sdata[tid] += sdata[tid + 128]; __syncthreads(); }
    if (blockSize >= 128) { if (tid < 64) sdata[tid] += sdata[tid + 64]; __syncthreads(); }

    if (tid < 32) warpReduce_v7<blockSize>(sdata, tid);

    if (tid == 0) {
        atomicAdd(out, sdata[0]);
    }
}