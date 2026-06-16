# cuda_kernel - CUDA 学习项目

cuda_kernel 是一个深入学习 CUDA 并行计算和优化的教学项目，包含多个模块，展示从基础到高级的 CUDA 编程技巧和性能优化方法。

## 项目结构

```
cuda_kernel/
├── DSA
│   └── Indexer.py
├── README.md
├── block_manager
│   └── block_manager.py
├── color_inversion
│   ├── README.md
│   ├── color_inversion.cu
│   └── color_inversion.py
├── conv_full
│   └── conv_full.cu
├── elementwise
│   ├── README.md
│   ├── add.cu
│   └── oneflow讲解
│       ├── oneflow.cu
│       └── oneflow讲解.md
├── gemm
│   ├── README.md
│   └── gemm.cu
├── matrix_add
│   ├── README.md
│   └── matrix_add.cu
├── matrix_copy
│   ├── matrix_copy.cu
│   └── matrix_copy.py
└── reduce
    ├── README.md
    ├── reduce_v0.cu
    ├── reduce_v1.cu
    ├── reduce_v2.cu
    ├── reduce_v3.cu
    ├── reduce_v4.cu
    ├── reduce_v5.cu
    ├── reduce_v6.cu
    ├── reduce_v7.cu
    ├── reducion.cuh
    ├── reducion_py.py
    └── reducion_trtion.py
```

## 模块介绍

### 1. elementwise/ - 元素级运算

**主题**：向量化内存访问与 float4 优化

**核心内容**：
- 基础的 CUDA 向量加法实现
- float4 宏定义和向量化加载/存储
- 内存对齐问题和尾元素处理
- CUDA 错误检查机制

**学习价值**：
- 理解 CUDA 线程模型基础
- 掌握向量化优化的核心概念
- 学习常见的内存访问陷阱

参考：[elementwise/README.md](elementwise/README.md)

### 2. matrix_add/ - 矩阵加法优化

**主题**：性能优化策略对比与基准测试

**核心内容**：
- 四种不同的 kernel 实现对比
  1. **朴素版本**：每线程处理一个元素
  2. **Grid-Stride 标量**：提升 occupancy
  3. **Grid-Stride float4**：向量化优化
  4. **二维 Grid-Stride**：矩阵友好的配置

- 完整的性能基准测试框架
  - CUDA 事件计时
  - 带宽计算和利用率统计
  - 加速比分析

- 大规模矩阵测试（4.3 亿元素）
- 正确性验证机制

**学习价值**：
- 理解 CUDA 网格和线程块配置对性能的影响
- 掌握性能测量和分析方法
- 学习如何进行有效的基准测试
- 对比不同优化策略的效果

参考：[matrix_add/README.md](matrix_add/README.md)

## CUDA 编程基础概念回顾

### 线程层次结构

```
Grid（一次 kernel 启动）
  └─ Block（线程块）
      └─ Thread（单个线程）
```

### 关键编程模式

| 模式 | 用途 | 场景 |
|------|------|------|
| **Grid-Stride Loop** | 线程处理多个元素 | 大规模数据，提升 occupancy |
| **向量化访问** | float4/float2 一次读写 | 内存密集型，提升带宽利用率 |
| **共享内存** | 线程块内快速数据共享 | 数据重用高的算法 |
| **原子操作** | 线程安全的全局操作 | 并行归约、计数器 |

## 性能优化关键指标

### 硬件资源
- **SM（流多处理器）**：并行执行线程块
- **Warp（束）**：32 个线程的执行单元
- **Occupancy**：活跃 warp 数 / 最大 warp 数

### 执行效率
- **理论带宽**：根据硬件参数计算的峰值
- **实际带宽**：从执行时间反推
- **带宽利用率**：实际 / 理论

### 性能问题诊断
- **Low Occupancy**：调整块大小或启动更多块
- **内存瓶颈**：使用向量化、缓存优化
- **指令依赖**：重新安排计算顺序

## 快速开始

### 环境要求
- CUDA Toolkit 11.0 或更新版本
- 支持 CUDA 的 NVIDIA GPU
- Linux / Windows / macOS（安装了 CUDA）

### 编译和运行

```bash
# 编译 elementwise 示例
cd elementwise
nvcc -O3 add.cu -o add
./add

# 编译 matrix_add 示例
cd ../matrix_add
nvcc -O3 matrix_add.cu -o matrix_add
./matrix_add
```

### 使用 Makefile（可选）

如果项目包含 Makefile：

```bash
make all      # 编译所有 kernel
make clean    # 清理编译产物
make run      # 编译并运行所有示例
```

## 常见编译错误处理

| 错误 | 原因 | 解决 |
|------|------|------|
| `nvcc: command not found` | CUDA 未安装 | 安装 CUDA Toolkit |
| `cannot find -lcudart` | 链接错误 | 检查 LD_LIBRARY_PATH |
| `-arch` 指定错误 | 计算能力不匹配 | 使用 `nvcc --version` 检查支持的架构 |

## 学习路线

### 初级（入门理论）
1. 理解线程层次和内存层次
2. 学习基本的 kernel 写法
3. 完成 elementwise 示例

### 中级（优化实践）
1. 学习 grid-stride 循环
2. 尝试向量化优化
3. 完成 matrix_add 示例
4. 使用 NVIDIA Profiler 分析性能

### 高级（深度优化）
1. 使用共享内存优化算法
2. 实现线程级并行化
3. 性能建模和预测
4. 多 GPU 编程

## 性能优化建议

### 通用策略
1. **Measure First**：使用 profiler 识别瓶颈
2. **Occupancy Check**：确保 occupancy > 50%
3. **Memory Coalescing**：优化内存访问模式
4. **Bandwidth Utilization**：追求接近硬件峰值

### 调试技巧
- 使用 `printf()` 在 kernel 中调试（仅限计算能力 2.0+）
- 使用 `cuda-memcheck` 检测内存错误
- 使用 `nsys`/`nsight` 进行详细性能分析

## 参考资源

- [NVIDIA CUDA C Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [NVIDIA CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/)
- [GPU 优化之路 - 带宽分析](https://en.algorithmica.org/hpc/)

## 项目许可

本项目用于教学目的。

## 常见问题（FAQ）

**Q1: 我的 GPU 不支持 float4，如何修改代码？**
- 大多数现代 GPU 都支持。若有问题，检查计算能力（`nvidia-smi`）。
- 或者改用 `float2` 甚至标量版本。

**Q2: 程序出现段错误，如何调试？**
- 运行 `cuda-gdb ./program` 进行 GPU 调试
- 或者使用 `cuda-memcheck` 检测内存问题

**Q3: 如何在多 GPU 上运行？**
- 使用 `cudaSetDevice(device_id)` 切换设备
- 或使用 NVIDIA MPS（多进程服务）

**Q4: 为什么性能不如预期？**
- 检查 occupancy（使用 `nsys`）
- 分析内存访问模式（memory transactions）
- 确认没有同步开销

## 后续计划

- [ ] 添加共享内存优化示例
- [ ] 实现矩阵乘法（GEMM）基准测试
- [ ] 添加多 GPU 示例
- [ ] 性能profiling 工具集成

## 贡献

欢迎提交 Issue 和 Pull Request！

---

**最后更新**：2026-05-20

祝学习愉快！🚀
