#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define FLOAT4(a) *(float4*)(&(a))
#define CEIL(a, b)(((a) + (b) - 1) / (b))
#define CuDA_CHECK(err) _cuda_Check(err, __FILE__, __LINE__)

void _cuda_Check(cudaError_t err, const char* flie, int line){
    if (err != cudaSuccess){
        printf("CUDA Error: %s in %s at line %d\n", cudaGetErrorString(err), flie, line);
        exit(EXIT_FAILURE);
    }
    return;
};

__global__ void elementwise_add_float4(float* a, float* b, float* c, int N){
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    
    if (idx >= N) return;

    float4 tmp_a = FLOAT4(a[idx]);
    float4 tmp_b = FLOAT4(b[idx]);
    float4 tmp_c;

    tmp_c.x = tmp_a.x + tmp_b.x;
    tmp_c.y = tmp_a.y + tmp_b.y;
    tmp_c.z = tmp_a.z + tmp_b.z;
    tmp_c.w = tmp_a.w + tmp_b.w;
    FLOAT4(c[idx]) = tmp_c;
}

int main() {
    constexpr int N = 7;

    float* a_h = (float*)malloc(N * sizeof(float));
    float* b_h = (float*)malloc(N * sizeof(float));
    float* c_h = (float*)malloc(N * sizeof(float));

    for(int i = 0; i < N; i++){
        a_h[i] = i;
        b_h[i] = N - i - 1;
    }

    float* a_d = nullptr;
    float* b_d = nullptr;
    float* c_d = nullptr;

    CuDA_CHECK(cudaMalloc(&a_d, N * sizeof(float)));
    CuDA_CHECK(cudaMalloc(&b_d, N * sizeof(float)));
    CuDA_CHECK(cudaMalloc(&c_d, N * sizeof(float)));

    CuDA_CHECK(cudaMemcpy(a_d, a_h, N * sizeof(float), cudaMemcpyHostToDevice));
    CuDA_CHECK(cudaMemcpy(b_d, b_h, N * sizeof(float), cudaMemcpyHostToDevice));

    int block_size = 256;
    int grid_size = CEIL(N, block_size * 4);
    elementwise_add_float4<<<grid_size, block_size>>>(a_d, b_d, c_d, N);

    CuDA_CHECK(cudaMemcpy(c_h, c_d, N * sizeof(float), cudaMemcpyDeviceToHost));

    printf("a_h:\n");
    for(int i = 0; i < N; i++){
        if (i == N - 1) printf("%f\n", a_h[i]);
        else printf("%f, ", a_h[i]);
    }
    printf("\nb_h:\n");
    for(int i = 0; i < N; i++){
        if (i == N - 1) printf("%f\n", b_h[i]);
        else printf("%f, ", b_h[i]);
    }
    printf("\nc_h:\n");
    for(int i = 0; i < N; i++){
        if (i == N - 1) printf("%f\n", c_h[i]);
        else printf("%f, ", c_h[i]);
    }

    return 0;
}