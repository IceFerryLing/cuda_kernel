# color_inversion

一个用于演示“图像反色（color inversion）”的 CUDA / Triton 算子。

## 目录说明

- `color_inversion.py`：Triton 版本实现，使用二维 program grid 处理 RGBA 图像。
- `color_inversion.cu`：CUDA 版本实现，包含多个反色 kernel 的演示与简单性能测试。

## 功能简介

反色的核心公式很简单：

- `new_value = 255 - old_value`

在本项目里：

- 只反转 RGB 三个通道
- Alpha 通道保持不变
- 支持二维图像块处理，并通过边界 mask 处理非整块尺寸

## Triton 版本：`color_inversion.py`

### 主要思路

Triton kernel 会把图像按 `BLOCK_SIZE_X x BLOCK_SIZE_Y` 划分为很多块：

- `tl.program_id(0)`：当前块在“行方向”的索引
- `tl.program_id(1)`：当前块在“列方向”的索引
- `rx` / `ry`：块内像素坐标
- `mask`：用于处理边界，避免越界访问
- `base_offsets`：把 `(row, col)` 转成一维内存偏移

### 输入要求

- `image`：PyTorch Tensor
- 图像内存布局需为 RGBA 连续排列
- 建议使用 `contiguous()`，并确保数据类型与 kernel 期望一致

### 使用方式

```python
import torch
from color_inversion.color_inversion import solve

image = torch.zeros((H, W, 4), dtype=torch.uint8, device="cuda").contiguous()
out = solve(image, W, H)
```

## CUDA 版本：`color_inversion.cu`

### 主要内容

这个文件里展示了多种反色 kernel：

- `invert_naive`：最基础版本，一个线程处理一个元素
- `invert_stride`：使用 stride 扩展到更大输入
- `invert_rgba_uchar4`：使用 `uchar4` 做向量化访问
- `invert_2D`：使用二维网格处理图像，最贴近图像处理场景

同时还包含了简单的性能测试函数 `run_bench`，可以比较不同 kernel 的吞吐表现。

### 编译方式

在 `color_inversion` 目录下执行：

```bash
nvcc color_inversion.cu -o color_inversion
```

如果需要运行或补充测试代码，可以在 `main()` 中调用对应 kernel 和 benchmark 函数。

