# gemm

这是一个用于演示和压测 **高性能 SGEMM（Single-precision General Matrix Multiply）** 的 CUDA 小项目。

它实现的是：

$$
C[M, N] = A[M, K] \times B[K, N]
$$

也就是说：

- `A` 的形状是 `M x K`
- `B` 的形状是 `K x N`
- `C` 的形状是 `M x N`

这个版本不是“能算就行”的朴素矩阵乘法，而是一个带有多种优化技巧的高性能 kernel，目标是尽量接近 cuBLAS 的性能。

---

## 1. 这个项目在做什么

这个文件 `gemm.cu` 包含两部分内容：

1. **自定义 SGEMM kernel**
   - 使用 CUDA 自己实现矩阵乘法
   - 重点展示 GPU 上的分块、shared memory、寄存器复用、向量化访存等优化

2. **Benchmark 与正确性验证**
   - 和 cuBLAS 的 `cublasSgemm` 对比
   - 测试多个不同大小的矩阵
   - 打印耗时、TFLOPS、误差等信息

你可以把它理解成：

- 前半部分：讲“怎么快地算”
- 后半部分：讲“怎么算得对、快多少”

---

## 2. 代码结构总览

从上到下，`gemm.cu` 大致分成这几块：

1. **头文件与宏定义**
   - CUDA / cuBLAS 依赖
   - `FLOAT4` 宏
   - block / warp / thread 的各种常量

2. **核心 kernel：`matrix_multiplication_kernel`**
   - 真正执行矩阵乘法的地方

3. **host 端 launcher：`solve`**
   - 给外部调用的入口

4. **benchmark 辅助代码**
   - `CUDA_CHECK`
   - `CUBLAS_CHECK`
   - `launch_ours`
   - `launch_cublas`
   - `time_kernel`
   - `print_device_info`

5. **`main()`**
   - 构造测试数据
   - 跑正确性验证
   - 跑性能测试
   - 输出结果表格

---

## 3. 先看核心目标：为什么这个 kernel 要这么写

普通的矩阵乘法可以直接写成三层循环：

```text
for m in M
  for n in N
    for k in K
      C[m, n] += A[m, k] * B[k, n]
```

这当然正确，但在 GPU 上通常很慢，因为：

- 全局内存访问太多
- 重复读取相同数据
- 线程之间没有合理分工
- 访存不连续，带宽利用率低
- shared memory / 寄存器没有充分利用

所以这个 kernel 的核心思想是：

### 把大矩阵切成小块，然后让 GPU 上的线程组协同完成

具体做法：

- 一个 block 负责输出矩阵 `C` 的一个 `128 x 128` tile
- 在 K 方向上每次推进 `8`
- 线程再进一步分工，每个线程负责一个 `8 x 8` 的输出子块
- 使用 shared memory 暂存 A / B 的 tile
- 使用寄存器做最终累加
- 使用向量化访存减少指令数
- 使用 swizzle / lane 重排减少 bank conflict

---

## 4. 最重要的优化点：这一版到底优化了什么

代码顶部已经总结了优化项，这里逐条解释一下。

### 4.1 三级分块：Block tile -> Warp tile -> Thread tile

#### 位置

对应这些常量：

- `BLOCK_M = 128`
- `BLOCK_N = 128`
- `BLOCK_K = 8`
- `THREAD_C_LAYOUT_X`
- `THREAD_C_LAYOUT_Y`
- `THREAD_C_X_TILE_SIZE`
- `THREAD_C_Y_TILE_SIZE`

#### 含义

矩阵乘法不是让一个线程从头算到尾，而是拆成多层：

- **Block 级**：一个 block 处理 `128 x 128` 的输出大块
- **Warp 级**：一个 warp 负责输出块中的一部分区域
- **Thread 级**：每个线程负责最终的 `8 x 8` 小块

#### 为什么这么做

这样可以让：

- 数据复用更强
- 线程职责更明确
- shared memory 访问更规整
- 寄存器累加更高效

---

### 4.2 Shared memory 双缓冲（ping-pong）

#### 位置

```cpp
__shared__ float sA[2][BLOCK_K][BLOCK_M];
__shared__ float sB[2][BLOCK_K][BLOCK_N];
```

以及：

```cpp
bufferId ^= 1;
```

#### 含义

shared memory 分成两份：

- 一份正在被计算使用
- 另一份同时预取下一块数据

#### 为什么有用

这样可以把：

- **当前 tile 的计算**
- **下一 tile 的加载**

尽量重叠起来，减少等待全局内存数据的时间。

这就是典型的 **compute / memory overlap** 思路。

---

### 4.3 寄存器双缓冲 + 软件流水

#### 位置

```cpp
float tCsA[2][THREAD_C_Y_TILE_SIZE];
float tCsB[2][THREAD_C_X_TILE_SIZE];
```

以及内层：

```cpp
for (int tk = 0; tk < BLOCK_K + 1; ++tk)
```

#### 含义

寄存器里也准备两份缓存：

- 一份存当前正在算的数据
- 一份存刚预取的新数据

#### 为什么要这样写

因为加载和计算可以交错进行：

- 先把 `tk` 的数据预取到寄存器
- 再用 `tk-1` 的数据做乘加
- 这样可以减少“先加载、再计算、再加载”的串行等待

这叫 **software pipelining**。

---

### 4.4 FLOAT4 向量化访存

#### 位置

```cpp
#define FLOAT4(x) (reinterpret_cast<float4 *>(&(x))[0])
```

以及：

```cpp
FLOAT4(tCsA[...]) = FLOAT4(...);
FLOAT4(tCsB[...]) = FLOAT4(...);
```

#### 含义

一次读写 4 个 float，也就是一次处理 16 字节数据。

#### 为什么快

因为这样：

- 指令更少
- 访存更容易对齐
- GPU 更容易发出宽访存指令

本质上就是把“小碎片访问”变成“大块连续访问”。

---

### 4.5 A 矩阵在 shared memory 中转置存放

#### 位置

```cpp
__shared__ float sA[2][BLOCK_K][BLOCK_M];
```

注意它的维度顺序是 `[K][M]`，不是 `[M][K]`。

#### 含义

原始 A 是按 `A[M, K]` 存放的，但在 shared memory 中改成 `[K][M]` 的形式。

#### 为什么这样做

因为后面计算时，线程更常需要沿着 M 方向连续读取 A 的某一列数据。

转置存放之后：

- 读取更连续
- 更容易向量化
- 更容易避免 bank conflict

---

### 4.6 XOR swizzle 消除 bank conflict

#### 位置

例如：

```cpp
(i + tAy) ^ ((tAx) << 2)
```

以及：

```cpp
r ^ (tk << 2)
```

#### 含义

用 XOR 对索引做扰动，让不同线程访问 shared memory 时尽量落在不同 bank 上。

#### 为什么重要

shared memory 如果多个线程落到同一个 bank，会发生 bank conflict，访问会串行化，性能下降。

swizzle 的目的就是让访问更“散开”。

---

### 4.7 Warp 内 lane 重排

#### 位置

```cpp
int lanex = (laneId & 15) >> 1;
int laney = ((laneId >> 4) << 1) + (laneId & 1);
```

#### 含义

warp 内的 32 个 lane 没有直接按 0..31 顺序去映射，而是重新排列成一个 8x4 的逻辑布局。

#### 为什么这么做

这样可以配合 swizzle 和向量化读写，进一步减少 bank conflict，让线程访问模式更规整。

---

### 4.8 Outer product / rank-1 update

#### 位置

```cpp
acc[tm][tn] += tCsA[...] * tCsB[...];
```

#### 含义

每次拿 A 的一列和 B 的一行做外积，然后累加到 `acc[8][8]` 上。

#### 为什么高效

因为同一个加载进来的值会被重复使用很多次：

- 一次 A 值会参与多个输出元素计算
- 一次 B 值也会参与多个输出元素计算

这会显著提升算术强度（arithmetic intensity）。

---

## 5. Kernel 的执行流程怎么理解

现在把 `matrix_multiplication_kernel` 拆开讲。

---

### 5.1 block 负责哪一块输出

```cpp
int col0 = blockIdx.x * BLOCK_N;
int row0 = blockIdx.y * BLOCK_M;
```

这表示当前 block 负责的输出 tile 左上角坐标是：

- 行起点 `row0`
- 列起点 `col0`

所以每个 block 处理的就是 `C` 的一个 `128 x 128` 子矩阵。

---

### 5.2 A / B 数据先搬进 shared memory

先把当前 K tile 的数据从全局内存搬进 shared memory：

- A 的 tile 放到 `sA`
- B 的 tile 放到 `sB`

这样后面计算的时候就不需要每次都从全局内存取数据。

---

### 5.3 主循环里做什么

主循环按 `BLOCK_K = 8` 为步长推进 K 维：

```cpp
for (int k = BLOCK_K; k < K + BLOCK_K; k += BLOCK_K)
```

每轮做两件事：

1. **用当前 tile 计算**
2. **预取下一 tile**

这是双缓冲最核心的地方。

---

### 5.4 内层 `tk` 循环做什么

```cpp
for (int tk = 0; tk < BLOCK_K + 1; ++tk)
```

这个循环故意写成 `BLOCK_K + 1` 次。

它的节奏是：

- `tk = 0`：先把第 0 个数据加载到寄存器
- `tk = 1..BLOCK_K-1`：边算前一个，边加载当前一个
- `tk = BLOCK_K`：只做最后一次计算

也就是说，它在手工模拟一个“取-算交错”的流水线。

---

### 5.5 写回 C 时为什么索引这么绕

最后写回 C 的索引不是简单的二维顺序，而是经过重新排布的。

这是为了：

- 让写回更连续
- 让多个 lane 同时写回时更合并（coalesced）
- 保持和前面的读取布局对称

这样读和写就形成了一个优化闭环。

---

## 6. Host 端 `solve()` 是干什么的

```cpp
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K)
```

这是外部调用的接口。

它会：

1. 根据 `BLOCK_M`、`BLOCK_N` 计算 grid
2. 启动 kernel
3. 等待 kernel 执行完成

也就是一个最基础的 launcher。

---

## 7. Benchmark 部分在做什么

benchmark 从 `CUDA_CHECK`、`CUBLAS_CHECK`、`time_kernel`、`launch_ours`、`launch_cublas` 这些函数开始。

---

### 7.1 为什么要写 benchmark

光有 kernel 不够，你还要知道：

- 算得对不对
- 速度怎么样
- 和 cuBLAS 差多少
- 在不同尺寸下表现如何

所以 benchmark 是这个项目的第二个重点。

---

### 7.2 `launch_ours`

这是我们自己的 kernel 启动封装，不带 `cudaDeviceSynchronize()`，方便计时。

---

### 7.3 `launch_cublas`

这个函数把行主序矩阵乘法转换成 cuBLAS 可以接受的形式。

因为 cuBLAS 是按列主序理解数据的，所以这里利用了转置视角：

$$
C^T = B^T \times A^T
$$

这样就可以直接拿列主序接口计算行主序结果。

---

### 7.4 `time_kernel`

这个函数做：

- warmup
- event 计时
- 计算平均耗时
- 计算 TFLOPS

最后返回一个 `BenchResult`。

---

### 7.5 `main()` 做了什么

`main()` 的逻辑是：

1. 打印设备信息
2. 创建 cuBLAS handle
3. 准备多组测试 shape
4. 生成随机输入
5. 分配显存并拷贝数据
6. 先验证结果是否和 cuBLAS 一致
7. 再跑 benchmark
8. 打印表格
9. 清理资源

---

## 8. 误差是怎么检查的

这里使用的是：

- 最大绝对误差 `max_abs_err`
- Frobenius 相对误差 `frob_rel`

### Frobenius 相对误差

$$
\frac{\|C - C_{ref}\|_F}{\|C_{ref}\|_F}
$$

这个指标比逐元素相对误差更稳，因为它不会对接近 0 的元素过于敏感。

---

## 9. 这份代码的输入输出约定

### 输入

- `A`：`M x K`
- `B`：`K x N`
- `C`：`M x N`
- 数据类型：`float`
- 内存布局：行主序（row-major）

### 输出

- `C = A x B`

---

## 10. 适合观察的几个测试场景

代码里专门测试了：

- 方阵：`256, 512, 1024, 2048, 4096, 8192`
- 长方阵：`1024x4096x1024` 等
- 非 128 倍数：`1000`、`4097`

这些测试能帮助你看到：

- 在规整尺寸下性能如何
- 在边界尺寸下正确性是否有问题
- tile 设计是否稳健

---

## 11. 为什么这份代码适合学习

这份代码很适合拿来学 GPU 编程，因为它把很多经典优化都放进去了：

- 分块（tiling）
- shared memory 缓存
- register blocking
- 向量化访存
- bank conflict 规避
- software pipelining
- 与 cuBLAS 对比验证

它不是最短的代码，但非常适合理解“高性能 GEMM 到底是怎么做出来的”。

---

## 12. 如果你想从这份代码里真正看懂性能优化

建议你按这个顺序看：

1. 先看 `solve()` 和 `main()`
2. 再看 block / warp / thread 常量
3. 再看 shared memory 的两张缓存表
4. 再看主循环里如何取数据、算数据、预取下一块
5. 最后看写回 C 的索引布局

这样你不会一上来就被一堆位运算和索引绕晕。

---

## 13. 一句话总结

这份 SGEMM 的核心思路可以概括成一句话：

> 把大矩阵切成块，让线程、warp、block 分层协作，把数据尽量放进 shared memory 和寄存器中复用，并通过向量化、swizzle 和软件流水把访存延迟尽可能隐藏起来。

---

## 14. 你可以怎么继续

如果你愿意，我还可以继续帮你做下面任意一种：

1. **把这个 README 再扩成“逐段代码对照版”**
2. **给 `gemm.cu` 添加更多中文注释**
3. **画一个 GEMM 数据流示意图写进 README**
4. **补一个编译运行说明，修正你当前的 nvcc 编译路径问题**
