# color_inversion

一个用于演示“图像反色（color inversion）”的 CUDA / Triton 小项目。

这个目录里同时提供了：

- `color_inversion.py`：Triton 版本
- `color_inversion.cu`：CUDA 版本

它们都在做同一件事：**把图像的 RGB 三个通道取反，Alpha 通道保持不变。**

---

## 1. 这个项目到底在做什么

反色是一个非常经典的小算子。对于 8-bit 图像中的每个颜色值，反色公式是：

$$
new\_value = 255 - old\_value
$$

如果原来的像素是：

- R = 10
- G = 80
- B = 200
- A = 255

那么反色之后变成：

- R = 245
- G = 175
- B = 55
- A = 255

也就是说：

- **RGB 反转**
- **透明度 Alpha 不动**

这个算子虽然简单，但很适合用来理解：

- 数据如何在 GPU 上分块
- 线程如何映射到像素
- 如何处理图像边界
- 如何做向量化访存和并行优化

---

## 2. 目录结构

```text
color_inversion/
├── color_inversion.cu   # CUDA 版本
├── color_inversion.py   # Triton 版本
└── README.md            # 当前文档
```

---

## 3. 两个版本各自负责什么

### 3.1 `color_inversion.py`

这是 Triton 实现。它的特点是：

- 用 Python 写 kernel
- 用二维 program grid 处理图像
- 逻辑比较贴近“把图像切块然后处理”的思路

适合：

- 学 Triton 基础
- 理解 `program_id`、`mask`、broadcast、pointer arithmetic

### 3.2 `color_inversion.cu`

这是 CUDA 实现。它包含多个不同风格的 kernel：

- 朴素版
- stride 版
- `uchar4` 向量化版
- 二维网格版

适合：

- 学 CUDA kernel 写法
- 对比不同并行方式的性能差异
- 理解图像处理里的访存优化

---

## 4. 数据是怎么排的

这个项目默认图像是 **RGBA** 格式，也就是每个像素有 4 个通道：

- R
- G
- B
- A

并且内存中是按行优先存放的。也就是：

```text
(row 0, col 0) 的 RGBA
(row 0, col 1) 的 RGBA
(row 0, col 2) 的 RGBA
...
(row 1, col 0) 的 RGBA
```

如果某个像素坐标是 `(row, col)`，那么它在一维数组中的起始位置就是：

$$
offset = (row \times width + col) \times 4
$$

这里乘 `4` 是因为每个像素有 4 个通道。

---

## 5. Triton 版本详细解读：`color_inversion.py`

### 5.1 Kernel 的基本想法

Triton kernel 不是“一个线程处理一个像素”的传统写法，而是“一个 program instance 处理一个 tile（块）”。

你的代码里：

- `BLOCK_SIZE_X = 32`
- `BLOCK_SIZE_Y = 32`

所以一个 program 会处理一个 `32 x 32` 的像素块。

也就是说：

- `program_id(0)` 负责块的“行方向”位置
- `program_id(1)` 负责块的“列方向”位置

可以把它理解成：

```text
图像 = 很多 32x32 小块拼起来
每个 Triton program 负责一个小块
```

---

### 5.2 `pid_x` 和 `pid_y` 是什么

```python
pid_x = tl.program_id(0)
pid_y = tl.program_id(1)
```

这两个值表示当前 program 在二维网格里的位置。

你可以把它们理解成：

- `pid_x`：第几个“行块”
- `pid_y`：第几个“列块”

所以第一个块的左上角可能是 `(0, 0)`，第二个块可能是 `(0, 32)`，第三个块可能是 `(32, 0)`，依次类推。

---

### 5.3 `rx` 和 `ry` 怎么算出来的

```python
rx = pid_x * BLOCK_SIZE_X + tl.arange(0, BLOCK_SIZE_X)
ry = pid_y * BLOCK_SIZE_Y + tl.arange(0, BLOCK_SIZE_Y)
```

这两行是在算**块内所有像素的行列坐标**。

#### `rx`

`rx` 是行坐标向量。

如果 `BLOCK_SIZE_X = 32`，并且 `pid_x = 1`，那么：

```text
rx = [32, 33, 34, ..., 63]
```

#### `ry`

`ry` 是列坐标向量。

如果 `BLOCK_SIZE_Y = 32`，并且 `pid_y = 2`，那么：

```text
ry = [64, 65, 66, ..., 95]
```

然后 Triton 会把它们广播成一个二维网格，表示当前块内的每个像素坐标对 `(row, col)`。

---

### 5.4 `mask` 为什么需要

```python
mask = (rx[:, None] < height) & (ry[None, :] < width)
```

这是边界保护。

因为图像尺寸不一定刚好是 `32 x 32` 的整数倍，所以最后一行或最后一列 block 可能会“越界”。

`mask` 的作用就是：

- `True`：这个位置是有效像素，可以读写
- `False`：这个位置越界，禁止访问

这可以避免非法内存访问。

#### 为什么要写成二维广播

- `rx[:, None]` 形状是 `(32, 1)`
- `ry[None, :]` 形状是 `(1, 32)`

它们广播后会变成 `(32, 32)` 的布尔矩阵。

这个矩阵和当前 tile 的像素形状正好一致。

---

### 5.5 `base_offsets` 是怎么来的

```python
base_offsets = (rx[:, None] * width + ry[None, :]) * 4
```

这一步是在把二维坐标 `(row, col)` 转成一维内存偏移。

对于 RGBA 图像：

```text
像素起始位置 = (row * width + col) * 4
```

这里得到的 `base_offsets` 是一个二维矩阵，每个元素对应一个像素的起始地址。

比如某个像素在 `(row=2, col=5)`，图像宽度 `width=10`：

```text
offset = (2 * 10 + 5) * 4 = 100
```

这意味着这个像素的 R 通道在 `image_ptr + 100`，G 在 `+101`，B 在 `+102`，A 在 `+103`。

---

### 5.6 `for i in range(3)` 为什么只循环 3 次

```python
for i in range(3):
	ptr = image_ptr + base_offsets + i
	val = tl.load(ptr, mask=mask)
	tl.store(ptr, 255 - val, mask=mask)
```

这里的 `i` 对应通道：

- `i = 0`：R
- `i = 1`：G
- `i = 2`：B

没有处理 `i = 3`，说明 **Alpha 通道保留原值**。

也就是说：

- 只做 RGB 反色
- 不改变透明度

---

### 5.7 `tl.load` / `tl.store` 在做什么

- `tl.load(ptr, mask=mask)`：从 `ptr` 指向的地址读数据
- `tl.store(ptr, 255 - val, mask=mask)`：把反色结果写回

`mask` 会让越界位置不执行读写。

为了更稳妥，通常还可以写成：

```python
val = tl.load(ptr, mask=mask, other=0)
```

这样即使某些位置被 mask 掉，读出来的值也有确定性。

---

### 5.8 一个完整的执行流程

假设图像大小是 `100 x 70`：

1. `solve()` 先计算 grid
2. Triton 启动很多个 program
3. 每个 program 负责一个 `32 x 32` tile
4. tile 内部算出所有 `(row, col)`
5. 根据 offset 找到 RGBA 像素
6. RGB 三个通道做 `255 - x`
7. 越界位置由 `mask` 屏蔽

---

### 5.9 Triton 版本可读成什么伪代码

```text
for 每个 32x32 图像块:
	计算这个块覆盖的行列坐标
	过滤掉越界像素
	对每个像素的 R/G/B:
		new = 255 - old
```

---

## 6. CUDA 版本详细解读：`color_inversion.cu`

### 6.1 为什么要写多个版本

这个文件里不是只有一个 kernel，而是多个版本，是为了比较不同写法的效果。

它们的关系可以理解成：

1. **先写最容易懂的版本**
2. **再写更高效的版本**
3. **最后比较性能**

这样你能看到 CUDA 优化是怎么一步一步加上去的。

---

### 6.2 `invert_naive`

```cpp
__global__ void invert_naive(unsigned char* image, int N) {
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	if (tid < N) {
		image[tid] = 255 - image[tid];
	}
}
```

这是最基础的写法：

- 一个线程处理一个元素
- 适合先理解 CUDA 的线程索引

缺点：

- 对大图像不够灵活
- 只适合一维数据思维

---

### 6.3 `invert_stride`

```cpp
__global__ void invert_stride(unsigned char* image, int N) {
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	int stride = gridDim.x * blockDim.x;

	for (int i = tid; i < N; i += stride) {
		image[i] = ~image[i];
	}
}
```

这个版本的重点是：**一个线程处理多个元素**。

它的好处是：

- 线程数可以少一些
- 线程复用更好
- 适合大输入

这里 `~image[i]` 等价于 `255 - image[i]`，前提是 `image[i]` 是 `unsigned char`。

---

### 6.4 `invert_rgba_uchar4`

```cpp
__global__ void invert_rgba_uchar4(unsigned char* image, int num_pixels) {
	uchar4* img4 = (uchar4*)image;
	...
}
```

这是向量化访问版本。

`uchar4` 表示 4 个 `unsigned char` 打包在一起，相当于一次处理一个 RGBA 像素。

好处：

- 访存更紧凑
- 更接近“像素”为单位的处理方式
- 更容易利用对齐访问

缺点：

- 需要数据对齐
- 输入必须适合按 4 字节一组来读写

---

### 6.5 `invert_2D`

```cpp
__global__ void invert_2D(unsigned char* image, int width, int height) {
	int row = blockIdx.y * blockDim.y + threadIdx.y;
	int col = blockIdx.x * blockDim.x + threadIdx.x;
	...
}
```

这是最像图像处理的版本。

它不是用一维下标，而是直接用二维坐标：

- `row`
- `col`

然后再算出一维偏移：

```cpp
int idx = (row * width + col) * 4;
```

这和 Triton 版的逻辑非常像。

它的优点是：

- 更自然
- 更适合图像这种二维数据
- 容易扩展到其他图像算子

---

## 7. CUDA 和 Triton 的区别怎么理解

### Triton 版本

- 写法更接近 Python
- 更适合做大块计算与原型开发
- 代码简洁
- 便于快速表达 tile 和广播逻辑

### CUDA 版本

- 更贴近底层 GPU 编程
- 可以写出更细粒度的优化策略
- 适合学习线程、block、warp、访存模式

### 简单理解

- Triton：更像“高层 GPU 编程”
- CUDA：更像“直接操控 GPU 线程”

---

## 8. 运行时最容易踩的坑

### 8.1 图像内存布局不对

这个项目默认图像是 RGBA 连续排列的。

如果你的图像是：

- BGR
- RGB
- CHW 格式
- 非连续 tensor

那结果可能不对。

### 8.2 dtype 不对

代码默认反色是针对 `0..255` 的 8-bit 值。

所以通常应该使用：

- `torch.uint8`

如果你输入的是 float，需要自己改常数和逻辑。

### 8.3 边界没处理好

如果图像宽高不是 tile 大小的整数倍，必须做边界保护。

Triton 版已经用了 `mask`。

CUDA 版的二维 kernel 也用了：

```cpp
if (col < width && row < height)
```

### 8.4 Alpha 通道是否要保留

当前实现是保留 Alpha。

如果你想把 Alpha 也反色，要把循环范围改成 4 个通道。

---

## 9. Triton 版调用示例

```python
import torch
from color_inversion.color_inversion import solve

H, W = 256, 256
image = torch.randint(0, 256, (H, W, 4), dtype=torch.uint8, device="cuda").contiguous()

out = solve(image, W, H)
print(out.shape)
```

如果你的输入已经是扁平化的，也可以先 `view(-1)`，但要确保内存布局与 kernel 的索引方式一致。

---

## 10. CUDA 版本编译方式

在 `color_inversion` 目录下编译：

```bash
nvcc color_inversion.cu -o color_inversion
```

如果你的环境需要额外链接库，再根据实际情况补充。

---

## 11. 这个项目能学到什么

看完这个项目，你可以把以下概念串起来：

- 什么是二维 program/grid
- 什么是 tile/block 处理
- 为什么需要 mask
- 怎么把 `(row, col)` 转成一维内存偏移
- 什么是 RGBA 内存布局
- CUDA 里怎么用 `uchar4` 做向量化访问
- 为什么图像处理很适合做二维并行

---

## 12. 如果你想继续扩展

你可以继续把这个项目扩展成：

- 灰度化
- 亮度/对比度调整
- 直方图均衡化
- 模糊滤波
- Sobel 边缘检测

这些图像算子都很适合用同样的“二维块 + 边界 mask”的思路来写。

---

## 13. 一句话总结

这个项目的本质就是：

> 把图像按块分配给 GPU 上的并行程序实例，然后对每个像素的 RGB 通道做 `255 - x` 的反色操作，同时正确处理边界和内存布局。

如果你愿意，我还可以继续给你补一个：

- **更像课程作业说明的 README 版本**
- **带流程图的 README 版本**
- **中英双语 README 版本**

