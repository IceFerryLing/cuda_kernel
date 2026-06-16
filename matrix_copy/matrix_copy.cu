#include <cuda_runtime.h>
#include <stdio.h>

__global__ void copy_naive(const float* src, float* dst, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < N) {
        dst[tid] = src[tid];
    }
}

__global__ void copy_stride(const float* src, float* dst, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < N; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void copy_vec4(const float* src, float* dst, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int vecN = N / 4;

    const float4* src4 = (const float4*)src;
    float4* dst4 = (float4*) dst;

    for (int i = tid; i < vecN; i += stride) {
        dst4[i] = src4[i];
    }

    int tail_idx = vecN * 4 + tid;
    if (tail_idx < N) {
        dst[tail_idx] = src[tail_idx];
    }
}

// 使用模板 T 接受任意可调用对象
template <typename T>
void run_bench(const char* name, T func, size_t bytes) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    func(); // Warmup
    cudaEventRecord(start);
    for (int i = 0; i < 100; i++) func();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    float gib_s = (bytes * 2.0f * 100) / (ms * 1e6f * 1.073741824f);
    printf("%-12s : %.2f GiB/s | Avg: %.3f ms\n", name, gib_s, ms / 100.0f);
}

int main() {
    const int N = 4097 * 4097, block = 256;
    const size_t bytes = N * sizeof(float);
    float *d_src, *d_dst;
    cudaMalloc(&d_src, bytes); cudaMalloc(&d_dst, bytes);

    int sms;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    int g_stride = sms * 32;

    run_bench("Naive", [=](){ copy_naive<<<(N+block-1)/block, block>>>(d_src, d_dst, N); }, bytes);
    run_bench("Stride", [=](){ copy_stride<<<g_stride, block>>>(d_src, d_dst, N); }, bytes);
    run_bench("Vec4", [=](){
        copy_vec4<<<g_stride, block>>>(d_src,d_dst, N);
    }, bytes);

    cudaFree(d_src); cudaFree(d_dst);
    return 0;
}