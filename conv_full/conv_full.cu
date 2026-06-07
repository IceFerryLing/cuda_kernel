#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <math.h>
#include <time.h>

// ==================== 错误检查宏 ====================
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        printf("CUDA Error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

// ==================== CPU 卷积参考实现 ==============

/**
 * 二维卷积 CPU 实现（参考标准）
 * 
 * @param input   输入张量，形状 [N, C, H, W]，NCHW 布局，数据类型 float
 * @param weight  卷积核权重，形状 [K, C, R, S]，其中 R 为核高，S 为核宽
 * @param bias    偏置项，形状 [K]，可为 nullptr（表示无偏置）
 * @param output  输出张量，形状 [N, K, H_out, W_out]，调用者需分配内存
 * @param N       批次大小（batch size）
 * @param C       输入通道数
 * @param H       输入高度
 * @param W       输入宽度
 * @param K       输出通道数（卷积核个数）
 * @param R       卷积核高度
 * @param S       卷积核宽度
 * @param pad_h   高度方向的零填充数量（上下各 pad_h 行）
 * @param pad_w   宽度方向的零填充数量（左右各 pad_w 列）
 * @param stride_h 高度方向的步长
 * @param stride_w 宽度方向的步长
 */

void conv2d_cpu(const float* input, const float* weight, const float* bias, 
            float* output, int N, int C, int H, int W, int K, int R, int S,
            int pad_h, int pad_w, int stride_h, int stride_w){

            int H_out = (H + pad_h*2 - R)/stride_h + 1;
            int W_out = (W + pad_w*2 - S)/stride_w + 1;
                
            for (int n = 0; n < N; ++n) {
                for (int k = 0; k < K; ++k) {
                    for (int oh = 0; oh < H_out; ++oh) {
                        for (int ow = 0; ow < W_out; ++ow) {
                            float sum = (bias != nullptr) ? bias[k] : 0.0f;
                            for (int c = 0; c < C; ++c) {
                                for (int r = 0; r < R; ++r) {
                                    int in_h = oh * stride_h + r - pad_h;
                                    if (in_h < 0 || in_h >= H) continue;
                                    for (int s = 0; s < S; ++s) {
                                        int in_w = ow * stride_w + s - pad_w;
                                        if (in_w < 0 || in_w >= W) continue;
                                        int in_idx = ((n * C + c) * H + in_h) * W + in_w;
                                        int w_idx  = (((k * C + c) * R + r) * S + s);
                                        sum += input[in_idx] * weight[w_idx];
                                    }
                                }
                            }
                        int out_idx = (((n * K + k) * H_out) + oh) * W_out + ow;
                        output[out_idx] = sum;
                        }
                    }
                }
            }
        }

// ==================== CUDA 卷积核（朴素全局内存版）====================
/**
 * CUDA 卷积核（朴素全局内存版）
 * 每个线程计算一个输出点
 * 
 * @param input     输入张量，设备内存，形状 [N, C, H, W]
 * @param weight    卷积核权重，设备内存，形状 [K, C, R, S]
 * @param bias      偏置项，设备内存，形状 [K]，可为 nullptr
 * @param output    输出张量，设备内存，形状 [N, K, H_out, W_out]
 * @param N         批次大小
 * @param C         输入通道数
 * @param H         输入高度
 * @param W         输入宽度
 * @param K         输出通道数
 * @param R         卷积核高度
 * @param S         卷积核宽度
 * @param pad_h     高度方向填充数
 * @param pad_w     宽度方向填充数
 * @param stride_h  高度方向步长
 * @param stride_w  宽度方向步长
 * @param H_out     输出高度（由调用者计算传入）
 * @param W_out     输出宽度（由调用者计算传入）
 */

__global__ void  conv2d_cuda_kernel(const float* __restrict__ input, 
                                    const float* __restrict__ weight, 
                                    const float* __restrict__ bias,
                                    float* __restrict__ output,
                                    int N, int C, int H, int W, 
                                    int K, int R, int S, int pad_h, int pad_w,
                                    int stride_h, int stride_w, 
                                    int H_out, int W_out)

{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * K * H_out * W_out;
    if (idx >= total) return;

    // 解索引
    int ow = idx % W_out; 
    int oh = (idx / W_out) % H_out;
    int k  = (idx / (W_out * H_out)) % K;
    int n  = idx / (W_out * H_out * K);

    float sum = (bias != nullptr) ? bias[k] : 0.0f;

    for (int c = 0; c < C; ++c) {
        for (int r = 0; r < R; ++r) {
            int in_h = oh * stride_h + r - pad_h;
            if (in_h < 0 || in_h >= H) continue;
            for (int s = 0; s < S; ++s) {
                int in_w = ow * stride_w + s - pad_w;
                if (in_w < 0 || in_w >= W) continue;
                int in_idx = ((n * C + c) * H + in_h) * W + in_w;
                int w_idx  = (((k * C + c) * R + r) * S + s);
                sum += input[in_idx] * weight[w_idx];
            }
        }
    }

    int out_idx = (((n * K + k) * H_out) + oh) * W_out + ow;
    output[out_idx] = sum;
}

// ==================== 主机端封装函数 ====================
/**
 * 主机端调用 CUDA 卷积的封装函数
 * 自动分配/释放设备内存，启动核函数，拷贝结果回主机
 * 
 * @param h_input   主机端输入张量，形状 [N, C, H, W]
 * @param h_weight  主机端卷积核权重，形状 [K, C, R, S]
 * @param h_bias    主机端偏置项，形状 [K]，可为 nullptr
 * @param h_output  主机端输出张量（已分配内存），结果写入此处
 * @param N         批次大小
 * @param C         输入通道数
 * @param H         输入高度
 * @param W         输入宽度
 * @param K         输出通道数
 * @param R         卷积核高度
 * @param S         卷积核宽度
 * @param pad_h     高度方向填充数
 * @param pad_w     宽度方向填充数
 * @param stride_h  高度方向步长
 * @param stride_w  宽度方向步长
 */
void conv2d_cuda(const float* h_input, const float* h_weight, const float* h_bias,
                 float* h_output,
                 int N, int C, int H, int W,
                 int K, int R, int S,
                 int pad_h, int pad_w,
                 int stride_h, int stride_w)
{
    int H_out = (H + 2*pad_h - R) / stride_h + 1;
    int W_out = (W + 2*pad_w - S) / stride_w + 1;

    size_t input_size  = N * C * H * W * sizeof(float);
    size_t weight_size = K * C * R * S * sizeof(float);
    size_t bias_size   = (h_bias != nullptr) ? K * sizeof(float) : 0;
    size_t output_size = N * K * H_out * W_out * sizeof(float);

    float *d_input, *d_weight, *d_bias = nullptr, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input,  input_size));
    CUDA_CHECK(cudaMalloc(&d_weight, weight_size));
    CUDA_CHECK(cudaMalloc(&d_output, output_size));
    if (h_bias != nullptr) {
        CUDA_CHECK(cudaMalloc(&d_bias, bias_size));
    }

    CUDA_CHECK(cudaMemcpy(d_input,  h_input,  input_size,  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weight, h_weight, weight_size, cudaMemcpyHostToDevice));
    if (h_bias != nullptr) {
        CUDA_CHECK(cudaMemcpy(d_bias, h_bias, bias_size, cudaMemcpyHostToDevice));
    }

    int total_elems = N * K * H_out * W_out;
    int threads = 256;
    int blocks = (total_elems + threads - 1) / threads;
    conv2d_cuda_kernel<<<blocks, threads>>>(d_input, d_weight, d_bias, d_output,
                                             N, C, H, W, K, R, S,
                                             pad_h, pad_w, stride_h, stride_w,
                                             H_out, W_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_output, d_output, output_size, cudaMemcpyDeviceToHost));

    cudaFree(d_input);
    cudaFree(d_weight);
    if (d_bias) cudaFree(d_bias);
    cudaFree(d_output);
}

// ==================== 辅助函数 ====================
/** 随机初始化浮点数组，范围 [low, high] */
void init_random(float* arr, int n, float low, float high) {
    for (int i = 0; i < n; ++i) {
        arr[i] = low + (high - low) * (float)rand() / RAND_MAX;
    }
}

/** 计算两个数组的最大绝对误差 */
float max_error(const float* a, const float* b, int n) {
    float max_err = 0.0f;
    for (int i = 0; i < n; ++i) {
        float err = fabs(a[i] - b[i]);
        if (err > max_err) max_err = err;
    }
    return max_err;
}

// ==================== 主函数测试 ====================
int main() {
    srand((unsigned)time(NULL));

    // 卷积参数配置
    int N = 10000;           // 批次大小
    int C = 10;           // 输入通道数
    int H = 10, W = 10;  // 输入高度/宽度
    int K = 10;           // 输出通道数（卷积核个数）
    int R = 1, S = 1;    // 卷积核高度/宽度
    int pad_h = 1, pad_w = 1;      // 填充数
    int stride_h = 1, stride_w = 1; // 步长

    int H_out = (H + 2*pad_h - R) / stride_h + 1;
    int W_out = (W + 2*pad_w - S) / stride_w + 1;
    printf("Output shape: (%d, %d, %d, %d)\n", N, K, H_out, W_out);

    // 分配主机内存
    size_t input_size  = N * C * H * W * sizeof(float);
    size_t weight_size = K * C * R * S * sizeof(float);
    size_t bias_size   = K * sizeof(float);
    size_t output_size = N * K * H_out * W_out * sizeof(float);

    float* h_input  = (float*)malloc(input_size);
    float* h_weight = (float*)malloc(weight_size);
    float* h_bias   = (float*)malloc(bias_size);
    float* h_output_cpu = (float*)malloc(output_size);
    float* h_output_gpu = (float*)malloc(output_size);

    // 随机初始化
    init_random(h_input,  N*C*H*W,  -1.0f, 1.0f);
    init_random(h_weight, K*C*R*S,  -0.5f, 0.5f);
    init_random(h_bias,   K,        -0.2f, 0.2f);

    // ---------- CPU 计算 ----------
    clock_t start = clock();
    conv2d_cpu(h_input, h_weight, h_bias, h_output_cpu,
               N, C, H, W, K, R, S, pad_h, pad_w, stride_h, stride_w);
    clock_t end = clock();
    double cpu_time = (double)(end - start) / CLOCKS_PER_SEC * 1000.0;
    printf("CPU time: %.3f ms\n", cpu_time);

    // ---------- GPU 计算 ----------
    cudaEvent_t gpu_start, gpu_stop;
    cudaEventCreate(&gpu_start);
    cudaEventCreate(&gpu_stop);
    cudaEventRecord(gpu_start);
    conv2d_cuda(h_input, h_weight, h_bias, h_output_gpu,
                N, C, H, W, K, R, S, pad_h, pad_w, stride_h, stride_w);
    cudaEventRecord(gpu_stop);
    cudaEventSynchronize(gpu_stop);
    float gpu_time_ms = 0;
    cudaEventElapsedTime(&gpu_time_ms, gpu_start, gpu_stop);
    printf("GPU time: %.3f ms\n", gpu_time_ms);
    cudaEventDestroy(gpu_start);
    cudaEventDestroy(gpu_stop);

    // ---------- 误差验证 ----------
    float err = max_error(h_output_cpu, h_output_gpu, N * K * H_out * W_out);
    printf("Max absolute error: %e\n", err);
    if (err < 1e-5f) {
        printf("Test PASSED\n");
    } else {
        printf("Test FAILED\n");
    }

    // 清理内存
    free(h_input);
    free(h_weight);
    free(h_bias);
    free(h_output_cpu);
    free(h_output_gpu);

    return 0;
}