# OneFlow elementwise CUDA 实现讲解

参考文章：[CUDA学习之路[7]：详解oneflow的element_wise代码](https://dlog.com.cn/posts/cuda07/one_flow/)

本文结合本目录下的 `oneflow.cu`，整理 OneFlow element-wise CUDA 模板的设计思路。它的目标不是只写一个固定的 `add` 或 `mul` kernel，而是抽象出一套通用框架，让一元、二元、三元逐元素算子都能复用同一套启动、向量化访存、尾部处理和对齐检查逻辑。

## 1. element-wise 算子的性能瓶颈

element-wise 算子对每个元素独立计算，例如：

```cpp
c[i] = a[i] + b[i];
z[i] = x[i] * y[i];
y[i] = relu(x[i]);
```

这类算子的计算量通常很小，单个元素只做一次或几次简单算术。因此它们大多数时候不是被计算能力限制，而是被全局内存读写带宽限制。

以二元加法为例，每个元素需要读取 `a[i]`、`b[i]`，再写出 `c[i]`。如果每个线程只处理一个标量，指令和访存粒度都比较碎。优化的核心思路是：

- 让一个线程一次处理多个连续元素。
- 在地址满足对齐要求时，把标量访问变成向量化访问。
- 对不能整除 pack 大小的尾部元素单独处理。
- 用模板把这些逻辑封装起来，让不同 functor 复用。

## 2. 顶层结构

`oneflow.cu` 的核心命名空间是：

```cpp
namespace oneflow {
namespace cuda {
namespace elementwise {
```

主要组件可以分成几类：

| 组件 | 作用 |
| --- | --- |
| `GetNumBlocks` | 根据 GPU SM 数、每个 SM 最大线程数和数据量选择 grid 大小 |
| `PackType` / `Pack` / `Packed` | 描述一次向量化读写的数据包 |
| `PackSize` | 根据数据类型大小推导最大 pack 大小 |
| `ApplyPack` | 对一个 pack 中的多个元素执行 functor |
| `ApplyGeneric` | 真正的通用 CUDA kernel |
| `LaunchKernel` | 计算 pack 数、尾部元素并启动 kernel |
| `GenericLauncher` | 判断地址是否对齐，选择向量化或标量路径 |
| `Unary` / `Binary` / `Ternary` | 对外暴露的一元、二元、三元算子接口 |

从调用者视角看，只需要提供一个 functor 和输入输出指针，底层会自动处理 pack、对齐、grid 配置和尾部。

## 3. grid 大小：GetNumBlocks

代码中固定：

```cpp
constexpr int kBlockSize = 256;
constexpr int kNumWaves = 32;
```

`GetNumBlocks` 做了三件事：

1. 通过 `cudaGetDevice` 获取当前 GPU。
2. 查询当前 GPU 的 SM 数量 `cudaDevAttrMultiProcessorCount`。
3. 查询每个 SM 最大线程数 `cudaDevAttrMaxThreadsPerMultiProcessor`。

最后的 block 数计算逻辑是：

```cpp
min(ceil(n / kBlockSize), sm_count * tpm / kBlockSize * kNumWaves)
```

含义是：block 数至少覆盖数据规模，但不要无限增大。`kNumWaves = 32` 表示最多发射若干轮 wave 的 block，避免为超大数组创建过多 block。对于逐元素算子，kernel 内部还有 grid-stride loop，因此 block 数不需要和元素数量线性增长。

这里的 `n` 需要注意：在 `LaunchKernel` 中传给 `GetNumBlocks` 的不是原始元素数量，而是 `n_pack`。也就是说，如果 `float` 使用 `pack_size = 4`，原始有 4096 个元素，那么 kernel 的主循环只需要处理 1024 个 pack。每个 pack 内部再包含 4 个 `float`。

### 为什么要限制 block 数

一个直觉做法是让 block 数完全由数据量决定，比如 `ceil(n / 256)`。这样当然能覆盖所有数据，但对于超大数组会启动非常多 block。逐元素算子通常每个 block 的工作非常简单，过多 block 会增加调度开销，而且并不能让 SM 数量变多。

OneFlow 的思路是：

- 启动足够多的 block，让 GPU 有充分并行度。
- 不让 block 数无限增长。
- 剩下的数据交给 grid-stride loop 分批处理。

假设 GPU 有 80 个 SM，每个 SM 最多 2048 个线程，`kBlockSize = 256`，那么每个 SM 最多驻留的 block 数粗略为 `2048 / 256 = 8`。乘上 `kNumWaves = 32` 后，上限是：

```text
80 * 8 * 32 = 20480 blocks
```

这已经足够让 GPU 保持忙碌。再大的数组也不需要继续增加 block 数，grid-stride loop 会让每个线程继续处理后续 pack。

## 4. pack：把多个标量合成一次访问

向量化访存的关键是 pack。

```cpp
constexpr int kMaxPackBytes = 128 / 8; // 16 bytes
constexpr int kMaxPackSize = 8;
```

`kMaxPackBytes` 是 16 字节，表示单次 pack 最多希望覆盖 16 字节。`kMaxPackSize` 限制最多打包 8 个元素。

`PackSize<T>()` 的逻辑是：

```cpp
min(16 / sizeof(T), 8)
```

所以常见类型的 pack 大小为：

| 类型 | sizeof | pack size |
| --- | ---: | ---: |
| `float` | 4 | 4 |
| `half` | 2 | 8 |
| `double` | 8 | 2 |
| `int8_t` | 1 | 8 |

多输入算子会取所有输入输出类型 pack size 的最小值：

```cpp
PackSize<R, IN...>()
```

这样可以保证输出和所有输入都能按同一个 pack 粒度处理。

### pack size 的具体例子

假设调用的是：

```cpp
Binary(AddFunctor<float>{}, n, out, a, b, stream);
```

模板参数可以理解为：

```cpp
R = float
IN... = float, float
```

因此：

```cpp
PackSize<R, IN...>() = PackSize<float, float, float>() = 4
```

如果是混合类型：

```cpp
R = double
IN... = float, float
```

那么：

```cpp
PackSize<double>() = 2
PackSize<float>() = 4
PackSize<double, float, float>() = min(2, 4, 4) = 2
```

这时每个线程主路径一次处理 2 个元素，而不是 4 个。原因是输出 `double` 的单个元素已经占 8 字节，2 个 `double` 正好是 16 字节。

### pack 不等于 vector 类型写死

手写优化经常会直接使用 `float4`、`half2` 或 `int4`。OneFlow 这里没有把类型写死，而是通过 `Packed<T, pack_size>` 表示“连续的 `pack_size` 个 `T`”。这样同一套代码可以覆盖：

- `Packed<float, 4>`
- `Packed<double, 2>`
- `Packed<half, 8>`
- `Packed<int8_t, 8>`

这就是模板化 element-wise 框架比单个 `float4` kernel 更通用的地方。

## 5. Pack、Packed 与对齐

代码里有两个相关结构：

```cpp
template<typename T, int pack_size>
union Pack {
  PackType<T, pack_size> storage;
  T elem[pack_size];
};
```

`Pack` 用 `std::aligned_storage` 生成一块大小和对齐都满足要求的存储。它主要服务于对齐判断。

```cpp
template<typename T, int pack_size>
struct alignas(sizeof(T) * pack_size) Packed {
  union {
    T elem[pack_size];
  };
};
```

`Packed` 是 kernel 中实际读写的数据包。`alignas(sizeof(T) * pack_size)` 要求这个结构按照整个 pack 的字节数对齐。例如 `float` 的 pack size 为 4，则 `Packed<float, 4>` 是 16 字节对齐。

启动前会检查所有输入输出指针是否满足 pack 对齐：

```cpp
reinterpret_cast<uintptr_t>(ptr) % sizeof(Pack<T, pack_size>) == 0
```

只有全部指针都满足对齐要求时，才走最大 pack size 的向量化路径；否则退回 `pack_size = 1` 的标量路径。

这比简单强转成 `float4*` 更稳健，因为它显式检查了地址对齐，也保留了无法对齐时的 fallback。

### 内存布局示意

假设 `T = float`，`pack_size = 4`，原始数组是：

```text
a[0] a[1] a[2] a[3] | a[4] a[5] a[6] a[7] | a[8] ...
```

转换成 `Packed<float, 4>*` 之后，kernel 看到的是：

```text
pack_a[0] = { a[0], a[1], a[2], a[3] }
pack_a[1] = { a[4], a[5], a[6], a[7] }
pack_a[2] = { a[8], a[9], a[10], a[11] }
```

也就是说，`pack_a[i]` 对应原始数组中从 `i * 4` 开始的 4 个连续元素。

这能减少循环层面的访问次数。对 `float` 来说，一个线程的主路径不再是读一个 `float`、写一个 `float`，而是读写一个 16 字节的 pack。

### 为什么所有指针都要对齐

二元算子至少有三个指针：输出 `r`、输入 `a`、输入 `b`。只要其中一个指针没有满足 16 字节对齐，就不能安全地把所有指针都按 `Packed<float, 4>*` 访问。

所以 `IsAlignedForPack` 使用递归模板检查每一个指针：

```cpp
return current_ptr_is_aligned && IsAlignedForPack<pack_size>(others...);
```

所有指针都通过检查，才可以走向量化路径。

## 6. ApplyPack：一个线程处理一个 pack

`ApplyPack` 的职责是：给定若干输入 pack，返回一个输出 pack。

普通路径如下：

```cpp
for (int j = 0; j < pack_size; ++j) {
  ret.elem[j] = functor((in.elem[j])...);
}
```

这里使用了可变参数模板，`IN...` 可以是一组输入类型。例如二元算子时，`in.elem[j]...` 会展开成 `a.elem[j], b.elem[j]`。

### Apply2 快路径

代码里还有一个 `HasApply2` 检测：

```cpp
HasApply2<FunctorT>::value
```

如果 functor 定义了 `Apply2`，并且 `pack_size` 是偶数，就优先走：

```cpp
for (int j = 0; j < pack_size; j += 2) {
  functor.Apply2(ret.elem + j, (in.elem + j)...);
}
```

这个设计主要服务于半精度等类型。例如 `half` 可以把两个 half 合成一个 `half2`，然后使用 `__hmul2`、`__hadd2` 这类 SIMD 风格指令一次处理两个元素。普通 functor 不需要关心它；只有能从双元素处理获益的 functor 才实现 `Apply2`。

### `HasApply2` 是怎么判断的

`HasApply2` 使用的是 C++ 里的 SFINAE 技巧。核心代码是：

```cpp
template<typename C>
static one test(decltype(&C::Apply2));

template<typename C>
static two test(...);
```

如果 `C::Apply2` 存在，第一版 `test` 能匹配，返回类型是 `one`。如果不存在，第一版匹配失败，但不会导致编译错误，而是退到第二版 `test(...)`，返回类型是 `two`。

最后通过返回类型大小判断：

```cpp
sizeof(test<T>(0)) == sizeof(char)
```

这段代码的作用不是在运行期检查，而是在编译期选择 `ApplyPack` 的不同重载。

### 普通 functor 与 Apply2 functor

普通 functor 只需要实现：

```cpp
__device__ R operator()(A a, B b) const;
```

支持双元素优化的 functor 可以额外实现：

```cpp
__device__ void Apply2(R* out, const A* a, const B* b) const;
```

`Apply2` 接收的是指针，因为它一次会写出两个连续结果。对于 `half` 场景，内部可以把两个 `half` 解释成一个 `half2` 进行计算。

这也是为什么 `Apply2` 路径要求 `pack_size % 2 == 0`：如果 pack 内元素个数是奇数，就无法稳定地两两分组。

## 7. ApplyGeneric：通用 kernel

核心 kernel 是：

```cpp
template<int pack_size, typename FactoryT, typename R, typename... IN>
__global__ void ApplyGeneric(
    FactoryT factory,
    int64_t n_pack,
    Packed<R, pack_size>* pack_r,
    const Packed<IN, pack_size>*... pack_in,
    int64_t n_tail,
    R* tail_r,
    const IN*... tail_in)
```

它把数据分成两段：

- 前 `n_pack * pack_size` 个元素：走 pack 路径。
- 最后 `n_tail` 个元素：走标量 tail 路径。

pack 主循环：

```cpp
for (int64_t i = global_tid; i < n_pack; i += blockDim.x * gridDim.x) {
  pack_r[i] = ApplyPack<pack_size, decltype(functor), R, IN...>(
      functor, (pack_in[i])...);
}
```

这里使用 grid-stride loop，同一个线程可以处理多个 pack。这样即使 block 数被 `GetNumBlocks` 限制住，也能覆盖任意长度的数据。

尾部处理：

```cpp
if (global_tid < n_tail) {
  tail_r[global_tid] = functor((tail_in[global_tid])...);
}
```

这解决了手写 `float4` kernel 里常见的问题：当 `N` 不是 4 的倍数时，最后一个向量化访问可能越界。OneFlow 的写法把完整 pack 和 tail 拆开，tail 永远按标量处理，因此不会读写越界。

### grid-stride loop 的展开

假设：

```text
blockDim.x = 256
gridDim.x = 80
```

那么整个 grid 一轮能覆盖：

```text
256 * 80 = 20480 个 pack
```

线程的全局编号是：

```cpp
global_tid = blockIdx.x * kBlockSize + threadIdx.x;
```

每个线程处理的 pack 下标是：

```text
global_tid
global_tid + 20480
global_tid + 40960
...
```

这就是 grid-stride loop。它的好处是 kernel 启动配置可以和数据规模解耦，既能处理小数组，也能处理超大数组。

### tail 只需要少量线程

`n_tail` 一定小于 `pack_size`。例如 `float` 的 pack size 是 4，那么 `n_tail` 只可能是 0、1、2、3。

所以尾部处理只需要 grid 中前几个线程执行：

```cpp
if (global_tid < n_tail) {
  ...
}
```

这里不会使用 grid-stride loop，因为 tail 元素数量非常小。

## 8. LaunchKernel：拆分 pack 和 tail

`LaunchKernel` 负责把元素数量 `n` 拆成：

```cpp
const int64_t n_pack = n / pack_size;
const int64_t tail_offset = n_pack * pack_size;
const int64_t n_tail = n - tail_offset;
```

然后把原始指针转换成 pack 指针：

```cpp
reinterpret_cast<Packed<R, pack_size>*>(r)
reinterpret_cast<const Packed<IN, pack_size>*>(in)...
```

tail 指针则从 `tail_offset` 开始：

```cpp
r + tail_offset
(in + tail_offset)...
```

因此 `ApplyGeneric` 同时拿到 pack 视角和标量 tail 视角。这个拆分让 kernel 内部逻辑很清晰：主路径尽量使用向量化，尾部路径保证正确性。

### `N = 10`、`pack_size = 4` 的例子

假设原始数组有 10 个 `float`：

```text
0 1 2 3 | 4 5 6 7 | 8 9
```

`LaunchKernel` 会计算：

```cpp
n_pack = 10 / 4 = 2
tail_offset = 2 * 4 = 8
n_tail = 10 - 8 = 2
```

传给 kernel 的 pack 指针负责前 8 个元素：

```text
pack 0: 0 1 2 3
pack 1: 4 5 6 7
```

tail 指针从第 8 个元素开始：

```text
tail 0: 8
tail 1: 9
```

主循环只处理两个完整 pack。尾部两个元素按标量处理。整个过程不会访问 `a[10]` 或 `a[11]`，因此不会越界。

### `pack_size = 1` 时也是同一个 kernel

当对齐检查失败时，会调用：

```cpp
LaunchKernel<1>(...)
```

此时：

```cpp
n_pack = n
n_tail = 0
```

所有元素都走 pack 主路径，但每个 pack 只有一个元素。这样不用另外写一个标量 kernel，只需要复用同一个 `ApplyGeneric`。

## 9. GenericLauncher：自动选择向量化或标量路径

`GenericLauncher` 是启动逻辑的入口：

```cpp
constexpr int max_pack_size = PackSize<R, IN...>();
if (IsAlignedForPack<max_pack_size, R, IN...>(r, in...)) {
  return LaunchKernel<max_pack_size, FactoryT, R, IN...>(...);
} else {
  return LaunchKernel<1, FactoryT, R, IN...>(...);
}
```

它先在编译期计算理论上能使用的最大 pack size，再在运行期检查指针对齐。

这个组合很重要：

- pack size 由类型决定，适合放在编译期。
- 指针地址由实际 tensor 内存决定，只能运行期检查。
- 对齐时获得更好的访存效率。
- 不对齐时退回标量路径，优先保证正确性。

### 运行期 fallback 的意义

CUDA 中 `cudaMalloc` 返回的设备指针通常有足够高的对齐，但真实框架里 tensor 可能来自更复杂的内存切片。例如某个 tensor view 从原始 buffer 的中间位置开始：

```text
base pointer:  16 字节对齐
view pointer:  base + 4 bytes
```

这时 `view pointer` 对 `float` 是合法的，但不再满足 `float4` 所需的 16 字节对齐。如果强行使用向量化访问，可能带来未对齐访问问题或性能下降。

OneFlow 的做法是把这个判断集中在 launcher 中：

- 对齐：使用最大 pack size。
- 不对齐：使用 `pack_size = 1`。

调用者不需要自己判断，也不需要写两套 kernel。

## 10. Factory 与 functor

`ApplyGeneric` 不是直接保存 functor，而是接收一个 factory：

```cpp
auto functor = factory();
```

最简单的 factory 是：

```cpp
template<typename FunctorT>
struct SimpleFactory {
  explicit SimpleFactory(FunctorT functor) : tpl(functor) {}
  __device__ FunctorT operator()() const { return tpl; }
 private:
  FunctorT tpl;
};
```

对于普通无状态或轻量状态的 functor，`SimpleFactory` 就够用。更复杂的场景可以自定义 factory，在 device 侧构造需要的 functor。

### 为什么不直接把 functor 传进 kernel

很多简单 kernel 会直接写：

```cpp
kernel<<<...>>>(functor, ...);
```

这里引入 factory 的原因是给复杂 functor 留扩展空间。普通 functor 可以直接复制到 device 侧，但有些算子的 functor 可能需要在 device 侧根据上下文构造，或者包装一些不适合直接作为 kernel 参数的状态。

`SimpleFactory` 是最简单的一层适配：它保存一个 functor 模板对象，进入 kernel 后通过 `factory()` 生成实际使用的 functor。

对于本文这个简化版本，可以先把 factory 理解成“functor 的构造器”。它不会改变 element-wise 的核心逻辑，但让框架扩展性更好。

functor 的普通形式是：

```cpp
template<typename T>
struct AddFunctor {
  __device__ T operator()(T x, T y) const {
    return x + y;
  }
};
```

然后通过 `Binary` 调用：

```cpp
oneflow::cuda::elementwise::Binary(
    AddFunctor<float>{}, n, out, a, b, stream);
```

一个更完整的二元加法 functor 可以写成：

```cpp
struct AddFunctor {
  __device__ float operator()(float x, float y) const {
    return x + y;
  }
};
```

如果调用：

```cpp
Binary(AddFunctor{}, n, out, a, b, stream);
```

整体调用链是：

```text
Binary
  -> BinaryWithFactory(SimpleFactory<AddFunctor>)
    -> GenericLauncher<FactoryT, float, float, float>::Launch
      -> PackSize<float, float, float>()
      -> IsAlignedForPack<4>(out, a, b)
      -> LaunchKernel<4> 或 LaunchKernel<1>
        -> ApplyGeneric<<<...>>>
          -> ApplyPack
            -> AddFunctor::operator()
```

理解这条链之后，代码里大量模板就不再是零散的技巧，而是一层一层把“用户算子”包装成“高效 CUDA kernel”的过程。

## 11. Unary、Binary、Ternary 接口

文件最后提供了三组封装：

```cpp
Unary(functor, n, r, a, stream)
Binary(functor, n, r, a, b, stream)
Ternary(functor, n, r, a, b, c, stream)
```

这些函数本质上只是把不同输入个数转发给 `GenericLauncher`。真正的通用性来自 C++ 模板参数包：

```cpp
typename... IN
const IN*... in
```

所以如果后续需要扩展四元、五元 element-wise 算子，也可以沿用同样思路继续封装。

### 一元、二元、三元的模板参数展开

一元调用：

```cpp
Unary(functor, n, r, a, stream);
```

在 `GenericLauncher` 中可以理解为：

```cpp
R = output_type
IN... = input_type
```

二元调用：

```cpp
Binary(functor, n, r, a, b, stream);
```

对应：

```cpp
R = output_type
IN... = input_type_a, input_type_b
```

三元调用：

```cpp
Ternary(functor, n, r, a, b, c, stream);
```

对应：

```cpp
R = output_type
IN... = input_type_a, input_type_b, input_type_c
```

`ApplyGeneric` 不需要知道到底有几个输入，因为 `(pack_in[i])...` 和 `(tail_in[global_tid])...` 会在编译期自动展开。

## 12. 和手写 float4 kernel 的对比

仓库里的 `elementwise/add.cu` 展示了一个手写 `float4` 加法 kernel。它直观但有几个局限：

- 只适用于 `float`。
- 只适用于加法。
- 需要手动保证 16 字节对齐。
- 如果 `N` 不是 4 的倍数，尾部访问容易越界。
- 难以复用到一元、三元或 half2 优化。

OneFlow 这套模板解决的是工程化问题：

| 问题 | OneFlow 模板的处理 |
| --- | --- |
| 不同数据类型 | 用模板和 `PackSize` 推导 |
| 不同输入数量 | 用参数包 `IN...` |
| 不同算子逻辑 | 用 functor |
| 对齐不确定 | `IsAlignedForPack` 运行期检查 |
| 尾部元素 | `n_tail` 标量路径 |
| half2 等特殊优化 | functor 可选实现 `Apply2` |
| 超大数组 | grid-stride loop |

## 13. 常见问题和容易踩的坑

### 1. pack 路径会不会改变计算结果

对于普通逐元素算子，pack 只改变每个线程一次处理几个元素，不改变每个元素的计算公式。也就是说：

```cpp
ret.elem[j] = functor(in.elem[j]...)
```

和标量 kernel 的：

```cpp
r[i] = functor(in[i]...)
```

在语义上是一样的。区别主要在内存访问粒度和循环组织方式。

如果 functor 内部有非确定性逻辑、依赖全局状态，或者有副作用，就不适合直接套用这种 element-wise 模板。理想的 element-wise functor 应该是纯函数式的：输入一个或多个元素，返回一个输出元素。

### 2. `reinterpret_cast` 是否安全

这里的 `reinterpret_cast<Packed<T, pack_size>*>` 依赖两个前提：

- 指针地址满足 `Packed<T, pack_size>` 的对齐要求。
- 数据确实是连续存储的 `T` 数组。

`GenericLauncher` 处理了第一个前提。第二个前提由调用者或上层 tensor 实现保证。对于普通 contiguous tensor，这个假设成立；对于带 stride 的非连续 tensor，就不能直接把逻辑元素当作连续内存来 pack。

### 3. 为什么没有在 kernel 中检查 `n`

主路径使用的是 `n_pack`，尾部路径使用的是 `n_tail`。这两个值在 host 侧已经由 `n` 拆分出来。kernel 不需要再判断原始 `n`，因为：

- pack 主循环只遍历完整 pack。
- tail 分支只遍历剩余标量。

这种写法比在每次向量化访问前判断 `idx + pack_size <= n` 更干净，也减少了主循环里的边界判断。

### 4. `__launch_bounds__(kBlockSize)` 的作用

`ApplyGeneric` 上有：

```cpp
__global__ void __launch_bounds__(kBlockSize) ApplyGeneric(...)
```

`__launch_bounds__` 是给编译器的提示，说明这个 kernel 预期的 block size 是 `kBlockSize`。编译器可以基于这个信息做寄存器分配和 occupancy 相关优化。

这里 host 侧启动 kernel 时也确实使用：

```cpp
<<<num_blocks, kBlockSize, 0, stream>>>
```

因此 launch bounds 和实际启动配置是一致的。

### 5. pack size 越大越好吗

不一定。pack size 太小，向量化收益不足；pack size 太大，可能增加寄存器压力，也可能超出合适的单次访问宽度。这里用 16 字节作为上限，是一个比较常见的折中：

- `float4` 正好 16 字节。
- `double2` 正好 16 字节。
- `half8` 正好 16 字节。

同时又用 `kMaxPackSize = 8` 防止 `int8_t` 这类小类型 pack 到 16 个元素，避免单线程内部循环过长。

## 14. 可以如何扩展这套代码

### 增加四元算子

如果要支持四个输入，可以参考 `Ternary` 增加：

```cpp
template<typename FactoryT, typename R, typename A, typename B, typename C, typename D>
inline cudaError_t QuaternaryWithFactory(
    FactoryT factory, int64_t n, R* r,
    const A* a, const B* b, const C* c, const D* d,
    cudaStream_t stream) {
  return GenericLauncher<FactoryT, R, A, B, C, D>::Launch(
      factory, n, r, a, b, c, d, stream);
}
```

核心 kernel 不需要修改，因为它本来就通过 `IN...` 支持任意数量输入。

### 增加 half2 优化

要让某个 half functor 使用 `Apply2` 路径，需要：

1. functor 保留普通 `operator()`，保证标量路径可用。
2. 额外实现 `Apply2`，一次处理两个连续元素。
3. 确保 `Apply2` 的行为和两个连续的 `operator()` 语义一致。

这样当 `pack_size` 为偶数时，`ApplyPack` 会自动选择 `Apply2` 路径；否则仍然使用普通路径。

### 支持非连续 tensor

当前实现默认输入输出都是连续内存。如果要支持带 stride 的 tensor，不能简单使用 `Packed<T, pack_size>*`。可能的方向是：

- 在上层先把非连续 tensor 转成 contiguous。
- 写另一套 stride-aware kernel。
- 只在 stride 满足连续条件时走这套 pack 模板。

对于高性能框架来说，通常会在算子调度层区分这些情况，而不是让一个 kernel 覆盖所有内存布局。

## 15. 设计重点总结

OneFlow 的 element-wise 实现可以概括为一句话：

> 用模板把“算子逻辑”和“高效访存/启动策略”分离。

算子作者只需要关心每个元素怎么算；框架负责：

- 选择合适的 pack size。
- 检查输入输出指针对齐。
- 在对齐时使用向量化读写。
- 在不对齐时自动退回标量路径。
- 正确处理尾部元素。
- 使用 grid-stride loop 覆盖大规模数据。
- 为 `half2` 这类双元素指令预留优化入口。

这也是它比单独手写一个 `float4` kernel 更有价值的地方：手写 kernel 解决一个算子，通用 element-wise 模板解决一类算子。

## 16. 阅读代码建议

建议按下面顺序阅读 `oneflow.cu`：

1. 先看 `Unary`、`Binary`、`Ternary`，理解对外接口。
2. 跟进 `GenericLauncher::Launch`，看它如何选择 pack 路径。
3. 阅读 `PackSize` 和 `IsAlignedForPack`，理解 pack size 与对齐判断。
4. 阅读 `LaunchKernel`，理解 `n_pack`、`tail_offset`、`n_tail`。
5. 阅读 `ApplyGeneric`，理解主循环和尾部处理。
6. 最后看 `ApplyPack` 和 `HasApply2`，理解普通路径与双元素优化路径。

掌握这条调用链后，再回头看任何基于它实现的一元、二元或三元算子，都会清楚很多。
