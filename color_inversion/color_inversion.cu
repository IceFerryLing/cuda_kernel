#include <cuda_runtime.h>
#include <stdio.h>

//============================================================
// v1是最简单的版本，每个线程处理一个像素，适合小图像，但对于大图像性能较差
// v2使用 stride 访问，每个线程处理多个像素，适合大图像，但可能存在内存访问不连续的问题
// v3使用 uchar4 进行内存访问优化，每次处理4个像素分量，适合 RGBA 图像，但需要保证图像数据是对齐的
// v4使用 2D 网格和块，更符合图像处理的自然方式，适合各种尺寸的图像，但需要合理设置块大小以获得最佳性能
//============================================================

// v1: 每个线程处理一个像素
__global__ void invert_naive(unsigned char* image, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        image[tid] = 255 - image[tid];
    }
}

// v2: 每个线程处理多个像素，使用 stride 访问
__global__ void invert_stride(unsigned char* image, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    for (int i = tid; i < N; i += stride) {
        image[i] = ~image[i];  // ~x == 255 - x for unsigned char
    }
}

// v3: 使用 uchar4 进行内存访问优化
__global__ void invert_rgba_uchar4(unsigned char* image, int num_pixels) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    uchar4* img4 = (uchar4*)image;

    for (int i = tid; i < num_pixels; i += stride) {
        uchar4 p = img4[i];

        p.x = 255 - p.x;
        p.y = 255 - p.y;
        p.z = 255 - p.z;
        // p.w (alpha) 保持不变

        img4[i] = p;
    }
}

// v4: 2D 网格和块，适合处理图像
__global__ void invert_2D(unsigned char* image, int width, int height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col < width && row < height) {
        int idx = (row * width + col) * 4;
        image[idx + 0] = 255 - image[idx + 0];
        image[idx + 1] = 255 - image[idx + 1];
        image[idx + 2] = 255 - image[idx + 2];
        // alpha 不变
    }
}

// 性能测试模板函数
template <typename T>
void run_bench(const char* name, T func, size_t bytes, int iterations = 100) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    func(); // Warmup
    cudaDeviceSynchronize();

    cudaEventRecord(start);
    for (int i = 0; i < iterations; i++) {
        func();
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    // 读+写共 2*bytes
    double gb_s = ((double)bytes * 2.0 * iterations) / (ms * 1e6);

    printf("%-18s : %6.2f GB/s | Avg: %.4f ms\n", name, gb_s, ms / iterations);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

