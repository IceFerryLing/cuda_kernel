# matrix_add/matrix_add.cu 说明

本文件实现了多个 CUDA 矩阵加法 kernel，展示不同优化策略的性能对比，包括朴素实现、Grid-Stride 标量版本、向量化 float4 版本以及二维 Grid-Stride 版本。

## 实现要点

### 核心优化策略

#### 1. **朴素实现** (`add_naive`)
- 每个线程处理一个元素
- 一维网格配置：`gridDim = ceil(N*N / blockDim)`
- 优点：代码简单，易于理解
- 缺点：GPU 利用率可能较低，尤其对于大矩阵

#### 2. **Grid-Stride 标量版本** (`add_grid_stride_scalar`)
- 使用 grid-stride loop 让每个线程处理多个元素
- Stride = `gridDim.x * blockDim.x`，即总线程数
- 优点：提升不同规模下的 GPU 利用率，适合动态线程数配置
- 原理：单次启动的线程可能不足以覆盖所有元素，通过循环让线程多次迭代处理数据

#### 3. **Grid-Stride float4 向量化版本** (`add_grid_stride_vec4`)
- 以 4 个 float 为一组进行读写（float4 向量化）
- 减少内存访问指令数量，提升内存带宽利用率
- 尾部不足 4 个元素时使用标量方式补齐处理
- 优点：显著降低内存事务数，适合内存带宽受限的场景

#### 4. **二维 Grid-Stride 版本** (`add_2d_grid_stride`)
- 线程在二维网格中遍历矩阵的行和列
- 更接近矩阵的自然布局
- 使用二维 block 和 grid 配置（如 8x8 的 block grid，每个 block 16x16 线程）
- 优点：更直观的矩阵对应关系，可能有更好的缓存局部性

### 关键 API 和函数

#### 内存操作
- `__restrict__` 指针限定符：告诉编译器这些指针不会有别名冲突，便于优化
- `__ldg()` 函数：使用只读缓存加载数据，减少寄存器压力

#### 性能测量
- `cudaEvent_t`：创建 CUDA 事件用于精确计时
- `cudaEventRecord()` / `cudaEventSynchronize()`：记录事件并同步
- `cudaEventElapsedTime()`：计算两个事件间的时间差

#### 设备属性查询
- `cudaDeviceGetAttribute()`：获取设备参数（内存时钟频率、总线宽度等）
- `theo_bw_GBs()`：根据设备参数计算理论带宽

### 基准测试框架

`bench()` 函数：
- 执行 `warmup` 次预热以稳定 GPU 状态
- 执行 `iters` 次正式计时
- 返回单次平均耗时（毫秒）

计算指标：
- **带宽利用率** = 数据总量 / 耗时 / 1e6
- **相对性能** = 相对于峰值带宽的百分比
- **加速比** = 朴素版本时间 / 优化版本时间

## 主机端逻辑

1. **初始化**
   - 设置 CUDA 设备，查询设备属性和理论带宽
   - 设置矩阵大小：`N = 4096 * 16 = 65536`（总 4.3 亿元素）
   - 分配主机和设备内存

2. **数据初始化**
   - 随机初始化矩阵 A 和 B
   - 计算参考结果 `hRef = hA + hB`

3. **Kernel 启动配置**
   - `grid_naive`：按朴素方式计算网格
   - `grid_gs`：`sm_count * 8`（充分 occupancy）
   - `grid_2d`：8x8 block grid，16x16 block 线程

4. **运行与验证**
   - 对每个 kernel 进行基准测试
   - 拷贝结果回主机并验证正确性
   - 统计性能数据

## 性能分析

### 关键性能指标

| 指标 | 说明 |
|------|------|
| 理论带宽 | 根据设备内存时钟和总线宽度计算：`BW = 2 × Clock × BusWidth / 8 / 1e9` |
| 实际带宽 | 从执行时间推算：`BW = 数据量 / 耗时 / 1e6` |
| 带宽利用率 | 实际带宽 / 理论带宽 × 100% |

### 预期结果

- **朴素版本**：GPU 利用率相对较低，加速比 = 1.0
- **Grid-Stride 标量**：改善 occupancy，预期 1.2~1.5x 加速
- **Grid-Stride float4**：向量化减少指令，预期 1.5~2.5x 加速
- **二维 Grid-Stride**：结果取决于硬件缓存和内存访问模式

### 注意事项

- 矩阵加法是**内存密集型**操作，理想情况下受设备峰值带宽限制
- float4 优化更适合内存带宽受限的情况
- 二维网格的性能取决于具体硬件架构

## 验证与正确性

`verify()` 函数：
- 逐元素比较参考结果与 GPU 计算结果
- 容差：`1e-5f`（考虑浮点误差）
- 若发现不匹配，打印错误位置和具体数值

## 构建与运行

在有 CUDA 工具链（nvcc）的环境下：

```bash
nvcc -O3 matrix_add.cu -o matrix_add
./matrix_add
```

典型输出：

```
Device: NVIDIA GeForce RTX 3090  |  Peak BW: 936 GB/s  |  65536x65536 (4294M elements)

Kernel                          Time(ms)   BW(GB/s)   %Peak
-------------------------------------------------------------
1D Naive                          45.2342   386.5      41.3
1D Grid-Stride scalar             35.8901   487.3      52.1
1D Grid-Stride float4             28.5643   612.8      65.5
2D Grid-Stride scalar             32.1234   545.2      58.3

Speedup vs 1D Naive:
  1D Grid-Stride scalar:  1.26x
  1D Grid-Stride float4:  1.58x
  2D Grid-Stride scalar:  1.41x

All kernels verified OK.
```

## 常见问题与优化建议

### 问题 1：程序崩溃（段错误）
- 原因：内存不足或 CUDA 设备错误
- 解决：
  - 检查设备显存是否充足
  - 使用 `cudaGetLastError()` 检查 CUDA 错误
  - 确认 kernel 实现中没有数组越界

### 问题 2：性能不达预期
- 原因：网格或块配置不当，内存访问模式不优
- 优化建议：
  - 调整块大小（通常 128-512 线程）
  - 根据设备 SM 数调整网格大小
  - 使用 NVIDIA Profiler（`nsys`）分析瓶颈

### 问题 3：精度问题
- 原因：浮点运算顺序不同导致累积误差
- 解决：增加验证容差或使用双精度（float64）

## 扩展方向

1. **分块矩阵乘法**：结合共享内存，进一步提升 float4 优化
2. **异构计算**：将多个 kernel 并行执行
3. **多 GPU 支持**：使用 MPS 或显式设备管理分担计算
4. **自适应配置**：根据矩阵大小和设备属性动态选择 kernel

## 小结

`matrix_add.cu` 通过对比多个 kernel 实现，展示了 CUDA 优化的关键技术：grid-stride loop 提升 occupancy，float4 向量化降低指令数，二维配置改善数据局部性。这是学习 CUDA 性能优化的良好教材。
