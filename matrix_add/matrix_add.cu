#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>


/**
 * @brief 最基础的矩阵加法 kernel。
 *
 * 每个线程处理一个元素，直接计算 C[i] = A[i] + B[i]。
 *
 * @param[in] A 输入矩阵 A
 * @param[in] B 输入矩阵 B
 * @param[out] C 输出矩阵 C
 * @param N 矩阵维度，实际处理元素总数为 N * N
 */
__global__ void add_naive(const float* __restrict__ A,
                          const float* __restrict__ B,
                          float* __restrict__ C, int N) {
    int total = N * N;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < total) {
        C[tid] = A[tid] + B[tid];
    }
}

/**
 * @brief 使用 grid-stride 方式遍历的一维标量矩阵加法 kernel。
 *
 * 通过 grid-stride loop 让每个线程可以处理多个元素，提升在不同规模下的适应性。
 * 原理是线程通过增加步长（stride）来遍历整个数据集，适合处理大规模矩阵时保持较高的 GPU 利用率。
 * 
 * stride 的计算方法是：stride = gridDim.x * blockDim.x，即grid数目乘以每个block的线程数，表示每次循环线程跳过的元素数量。
 * 计算时展平矩阵为一维数组，线程 ID 从 0 到 total-1 遍历所有元素，步长为 stride。
 * 
 * @param[in] A 输入矩阵 A
 * @param[in] B 输入矩阵 B
 * @param[out] C 输出矩阵 C
 * @param N 矩阵维度，实际处理元素总数为 N * N
 */
__global__ void add_grid_stride_scalar(const float* __restrict__ A,
                                       const float* __restrict__ B,
                                       float* __restrict__ C, int N) {
    int total = N * N;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < total; i += stride) {
        C[i] = A[i] + B[i];
    }
}

/**
 * @brief 使用 float4 向量化加载的一维 grid-stride 矩阵加法 kernel。
 *
 * 
 * 该版本以 4 个 float 为一组进行读写，减少内存访问指令数量，适合内存带宽敏感场景。
 * 尾部不足 4 个元素时使用标量方式补齐处理。
 * float4 优化的原理是利用 GPU 的向量化内存访问能力，减少指令数量和内存事务，从而提升性能。
 *
 * @param[in] A 输入矩阵 A
 * @param[in] B 输入矩阵 B
 * @param[out] C 输出矩阵 C
 * @param N 矩阵维度，实际处理元素总数为 N * N
 */
__global__ void add_grid_stride_vec4(const float* __restrict__ A,
                                     const float* __restrict__ B,
                                     float* __restrict__ C, int N) {
    int total = N * N;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    const float4* A4 = reinterpret_cast<const float4*>(A);
    const float4* B4 = reinterpret_cast<const float4*>(B);
    float4*       C4 = reinterpret_cast<float4*>(C);

    int num_vec = total / 4;
    for (int i = tid; i < num_vec; i += stride) {
        float4 a = __ldg(A4 + i);
        float4 b = __ldg(B4 + i);
        float4 c;
        c.x = a.x + b.x;
        c.y = a.y + b.y;
        c.z = a.z + b.z;
        c.w = a.w + b.w;
        C4[i] = c;
    }
    int rem = num_vec * 4;
    for (int i = rem + tid; i < total; i += stride) {
        C[i] = A[i] + B[i];
    }
}

/**
 * @brief 使用二维 grid-stride 的矩阵加法 kernel。
 *
 * 线程在二维网格中分别遍历行和列，更接近矩阵的天然布局。
 *
 * @param[in] A 输入矩阵 A
 * @param[in] B 输入矩阵 B
 * @param[out] C 输出矩阵 C
 * @param N 矩阵维度，实际处理元素总数为 N * N
 */
__global__ void add_2d_grid_stride(const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float* __restrict__ C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int stride_y = gridDim.y * blockDim.y;
    int stride_x = gridDim.x * blockDim.x;

    for (int r = row; r < N; r += stride_y) {
        for (int c = col; c < N; c += stride_x) {
            int idx = r * N + c;
            C[idx] = A[idx] + B[idx];
        }
    }
}

/**
 * @brief 计算设备的理论显存带宽（GB/s）。
 *
 * @param dev CUDA 设备编号
 * @return float 理论带宽，单位为 GB/s
 */
float theo_bw_GBs(int dev) {
    int clock_kHz, bus_width;
    cudaDeviceGetAttribute(&clock_kHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&bus_width, cudaDevAttrGlobalMemoryBusWidth, dev);
    return (2.0f * clock_kHz * 1000.0f * (bus_width / 8)) / 1e9f;
}

/**
 * @brief 对指定 kernel 进行基准测试。
 *
 * 先执行 warmup 次以稳定运行状态，再执行 iters 次并统计平均耗时。
 *
 * @param fn Kernel 函数指针
 * @param grid Kernel 启动网格配置
 * @param block Kernel 启动线程块配置
 * @param dA 设备端矩阵 A
 * @param dB 设备端矩阵 B
 * @param dC 设备端矩阵 C
 * @param N 矩阵维度，实际处理元素总数为 N * N
 * @param warmup 预热次数
 * @param iters 计时次数
 * @param s CUDA 流，默认使用默认流
 * @return float 单次平均耗时，单位为毫秒
 */
typedef void (*kernel_fn)(const float*, const float*, float*, int);
float bench(kernel_fn fn, dim3 grid, dim3 block,
            const float* dA, const float* dB, float* dC, int N,
            int warmup, int iters, cudaStream_t s = 0) {
    for (int i = 0; i < warmup; ++i)
        fn<<<grid, block, 0, s>>>(dA, dB, dC, N);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start, s);
    for (int i = 0; i < iters; ++i)
        fn<<<grid, block, 0, s>>>(dA, dB, dC, N);
    cudaEventRecord(stop, s);
    cudaEventSynchronize(stop);
    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    return ms / iters;
}

/**
 * @brief 验证 GPU 输出是否与参考结果一致。
 *
 * @param ref 参考结果
 * @param out 待验证结果
 * @param N 矩阵维度，实际元素总数为 N * N
 * @return true 验证通过
 * @return false 存在误差超阈值的元素
 */
bool verify(const float* ref, const float* out, int N) {
    int total = N * N;
    for (int i = 0; i < total; ++i) {
        if (fabsf(ref[i] - out[i]) > 1e-5f) {
            printf("  mismatch at %d: %f vs %f\n", i, ref[i], out[i]);
            return false;
        }
    }
    return true;
}

/**
 * @brief 程序入口。
 *
 * 负责分配内存、初始化数据、运行不同版本的矩阵加法 kernel、统计性能并验证正确性。
 *
 * @return int 进程退出码
 */
int main() {
    int dev = 0;
    cudaSetDevice(dev);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);
    float peak_bw = theo_bw_GBs(dev);

    const int N = 4096 * 16;
    const int total = N * N;
    size_t bytes = total * sizeof(float);
    int warmup = 5, iters = 10;

    // 主机数据
    float *hA = (float*)malloc(bytes);
    float *hB = (float*)malloc(bytes);
    float *hRef = (float*)malloc(bytes);
    float *hC  = (float*)malloc(bytes);
    for (int i = 0; i < total; ++i) {
        hA[i] = (float)(rand() % 100) / 10.0f;
        hB[i] = (float)(rand() % 100) / 10.0f;
        hRef[i] = hA[i] + hB[i];
    }

    // 设备内存
    float *dA, *dB, *dC;
    cudaMalloc(&dA, bytes);
    cudaMalloc(&dB, bytes);
    cudaMalloc(&dC, bytes);
    cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice);

    printf("Device: %s  |  Peak BW: %.0f GB/s  |  %dx%d (%dM elements)\n\n",
           prop.name, peak_bw, N, N, total / (1024*1024));

    int sm_count = prop.multiProcessorCount;

    // ---------- 启动参数 ----------
    const int block_1d = 256;
    dim3 grid_naive((total + block_1d - 1) / block_1d);   // 覆盖全部元素
    dim3 grid_gs(sm_count * 8);                           // 一维 Grid‑Stride

    // 二维 Grid‑Stride： 8x8 个 block，每个 block 16x16 线程
    dim3 grid_2d(8, 8);
    dim3 block_2d(16, 16);

    // ---------- 运行 Kernel ----------
    const int K = 4;               // 四个 kernel
    float ms[K], bw[K];
    bool ok[K];

    // 1) Naive
    ms[0] = bench(add_naive, grid_naive, block_1d, dA, dB, dC, N, warmup, iters);
    cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost);
    ok[0] = verify(hRef, hC, N);
    bw[0] = (3.0 * bytes) / (ms[0] * 1e6);

    // 2) Grid‑Stride scalar
    ms[1] = bench(add_grid_stride_scalar, grid_gs, block_1d, dA, dB, dC, N, warmup, iters);
    cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost);
    ok[1] = verify(hRef, hC, N);
    bw[1] = (3.0 * bytes) / (ms[1] * 1e6);

    // 3) Grid‑Stride float4
    ms[2] = bench(add_grid_stride_vec4, grid_gs, block_1d, dA, dB, dC, N, warmup, iters);
    cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost);
    ok[2] = verify(hRef, hC, N);
    bw[2] = (3.0 * bytes) / (ms[2] * 1e6);

    // 4) 二维 Grid‑Stride
    ms[3] = bench(add_2d_grid_stride, grid_2d, block_2d, dA, dB, dC, N, warmup, iters);
    cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost);
    ok[3] = verify(hRef, hC, N);
    bw[3] = (3.0 * bytes) / (ms[3] * 1e6);

    // ---------- 输出结果 ----------
    printf("%-28s  Time(ms)   BW(GB/s)   %%Peak\n",
           "Kernel");
    printf("--------------------------------------------"
           "------------------\n");
    printf("%-28s  %7.4f    %7.1f    %5.1f\n",
           "1D Naive", ms[0], bw[0], bw[0]/peak_bw*100);
    printf("%-28s  %7.4f    %7.1f    %5.1f\n",
           "1D Grid-Stride scalar", ms[1], bw[1], bw[1]/peak_bw*100);
    printf("%-28s  %7.4f    %7.1f    %5.1f\n",
           "1D Grid-Stride float4", ms[2], bw[2], bw[2]/peak_bw*100);
    printf("%-28s  %7.4f    %7.1f    %5.1f\n",
           "2D Grid-Stride scalar", ms[3], bw[3], bw[3]/peak_bw*100);

    printf("\nSpeedup vs 1D Naive:\n");
    printf("  1D Grid-Stride scalar:  %.2fx\n", ms[0]/ms[1]);
    printf("  1D Grid-Stride float4:  %.2fx\n", ms[0]/ms[2]);
    printf("  2D Grid-Stride scalar:  %.2fx\n", ms[0]/ms[3]);

    bool all_ok = true;
    for (int i = 0; i < K; ++i) all_ok = all_ok && ok[i];
    printf("\n%s\n", all_ok ? "All kernels verified OK." : "Verification FAILED.");

    // 清理
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    free(hA); free(hB); free(hRef); free(hC);
    return 0;
}