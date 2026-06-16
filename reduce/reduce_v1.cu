#include <stdio.h>
#include <cuda_runtime.h>   

// 相对于v_0，v_1的优化点在于在计算索引时，使用了乘法代替了取模，避免了取模操作的性能开销，从而提高了性能。
// 取模运算会导致性能下降

// V_1:优化取模
__global__ void reduce_v1(const float* in, float* out, int N){
    __shared__ float sdata[1024];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    sdata[tid] = (tid < N) ? in[tid] : 0.0f;
    __syncthreads(); 
    
    // 步长翻倍
    for (int step = 1; step < blockDim.x; step *= 2){
        int index = 2 * step * tid;// ****优化点****
        if (index < blockDim.x){
            sdata[index] += sdata[index + step];
        }

        __syncthreads();
    }

    // 将结果写回全局内存，使用原子操作确保线程安全
    if (tid == 0) {
        atomicAdd(out, sdata[0]);
    }
}
