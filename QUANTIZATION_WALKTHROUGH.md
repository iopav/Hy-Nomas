# 从一行 F.linear 读懂 Hy-Nomas 的两套量化算子

这份文档回答一个具体问题。权重文件已经是 8 位，为什么推理时又出现一次 Quantize？打开 [DiT 的 forward](hymm/models/dit/modules/int8_stored_bf16_linear.py#L89-L99)，把 `x` 和 `self.weight_q` 分开看。后者是从磁盘读来的固定权重，前者是上一个模块刚算出来的特征。换一个输入、一个去噪步或一层网络，`x` 的数值就可能变化。原来的 8 位文件只解决了权重存储问题。要用低精度输入做矩阵乘法，还要在运行时处理 `x`。

**阅读顺序**　[先手算一次](#math) · [DiT 改前与改后](#dit) · [VAE 改前与改后](#vae) · [和 vLLM 的关系](#refs) · [验证与报告](#check) · [逐文件改动和补丁](#files)

代码以 `4607a15` 下的推理实现为准。DiT 原版取自 `2e6b677^`，VAE 原版取自 `ae2a2fb^`。带路径和行号的 Python 代码直接从对应文件提取，只添加中文注释，保留所在类或函数的缩进。标有“教学示例”的代码用于解释数学，不能直接替换 GPU 内核。最后的报告说明包含本地新增的量化收益表。

| 路径 | 权重在文件里怎么放 | 送进矩阵乘法的两个输入 | 每组的部分和 | 最终输出 |
|---|---|---|---|---|
| DiT 原版 W8A16 | INT8 + FP32 系数 | BF16 激活 × 还原的 BF16 权重 | 交给 PyTorch 的 `F.linear` | BF16 |
| DiT Group128 W8A8 | 同一份 INT8 + FP32 系数 | INT8 × INT8 | INT32 点积，转 FP32 缩放并累加 | BF16 |
| PixelUMM BF16 对照 | BF16 | BF16 × BF16 | 常规线性层 | BF16 |
| PixelUMM Triton FP8 | E4M3 + FP32 系数 | E4M3 × E4M3 | FP32 点积结果，FP32 缩放并累加 | BF16 |

这里“两套算子”指两个线性层实现。每套在非空输入上各启动两个主要 Triton 内核，一次量化激活，一次做矩阵乘法与缩放。VAE 还保留了原有的 DeepGEMM 和 CUTLASS 后端。表中最后一行只描述新写的 Triton 路径。

<a id="math"></a>

## 1. 把矩阵乘法缩小到能用纸笔算的程度

### 一行输入怎样变成一行输出

`F.linear(x, weight, bias)` 计算 `Y = X @ W.T + bias`。这里的 `@` 是矩阵乘法，`.T` 表示转置。假设输入形状是 `[2, 3, 256]`，合并前两维就得到 `M=6` 行，每行 `K=256` 个特征。权重 `[N=256, K=256]` 中每一行负责一种输出特征。输出先得到 `[6, 256]`，最后恢复为 `[2, 3, 256]`。这是教学尺寸，实际的 M 由这次调用拿到的张量决定。

```text
X 的第 m 行       [ x0, x1, …, x127 | x128, …, x255 ]
W 的第 n 行       [ w0, w1, …, w127 | w128, …, w255 ]
                     第一组点积 p0       第二组点积 p1
Y[m,n]            = 还原后的 p0 + 还原后的 p1 + bias[n]
```

`128` 沿特征维 K 切分。把一行 256 个特征切成两组后，输入依然有 6 行，Token 数量没变。这个数字和稀疏注意力的重排 tile、VAE 空间分块、历史帧预算分别属于不同代码路径。

### 缩放系数在保存什么

拿 INT8 做演示。某组最大绝对值是 2.54，约定用 127 表示它，那么一个整数单位约等于 `2.54 / 127 = 0.02`。把 1.01 除以 0.02 得到 50.5，按本实现的舍入规则得到 51，恢复为 1.02。这个 0.01 的差就是一次量化误差。组内如果混进非常大的离群值，同一组中较小的数就会变得更难区分。

| 一个位置要读的系数 | 上例中的形状 | 每个系数管哪些值 |
|---|---|---|
| 两套激活 XS | `[6, 2]` | 一行输入中的连续 128 个特征 |
| DiT 权重 WS | `[256, 2]` | 一个输出通道中的连续 128 个特征 |
| VAE 权重 WS | `[2, 2]` | 128 个输出通道 × 128 个输入特征 |

取输出 `Y[3,150]`，看后半段输入 `g=1`。两套算子都读取 `XS[3,1]`。DiT 要读取 `WS[150,1]`，VAE 要读取 `WS[150//128,1] = WS[1,1]`。这就是后面两份 GPU 代码中最值得对照的两条地址计算。

### 为什么要在循环里面乘 scale

下面把组长从 128 缩成 2，便于手算。假设已经拿到量化后的整数，第一组和第二组的还原比例不同。运行下列纯 Python 教学示例即可检查，整个过程不需要 GPU。

```python
qx = [[2, 3], [1, -1]]       # 一个 token 的两组激活
qw = [[4, 2], [5,  1]]       # 一个输出通道的两组权重
sx = [0.1, 0.2]              # 每组激活一个系数
sw = [0.5, 0.5]         # 两组权重系数碰巧相同
acc = 0.0
for g in range(2):
    dot = sum(a * b for a, b in zip(qx[g], qw[g]))
    acc += dot * sx[g] * sw[g]  # 每一组先恢复单位，再加入总和
print(round(acc, 3))             # 14 × 0.05 + 4 × 0.10 = 1.1
```

如果先把两个整数点积相加，只剩 18。乘第一组比例得到 0.9，乘第二组比例得到 1.8，都不等于 1.1。更直接的反例是把两个点积换成 4 和 14，整数总和仍是 18，正确结果却变成 1.6。只保留总和会丢失每组贡献，因此需要在 K 循环中分组缩放。偏置则属于整个输出，循环结束后只加一次。

<a id="dit"></a>

## 2. DiT 从 W8A16 到 Group128 W8A8

### 2.1 原来的代码每次调用都做了什么

沿着 `self.img_attn_q(img_modulated)` 或图像 MLP 的调用进入线性层。下面是加入 W8A8 前的实际实现。先看最后一行，再回头看 `dequant_weight`，就能知道 GPU 为什么会产生一份新的 BF16 权重。

`2e6b677^:hymm/models/dit/modules/int8_stored_bf16_linear.py:82–94`

```python
    def dequant_weight(self) -> torch.Tensor:
        # 把每个系数重复 128 次，让它能和每个权重元素一一相乘。
        scales = self.weight_scale.repeat_interleave(GROUP_SIZE, dim=1)
        # INT8 临时提升到 FP32，再按组还原。切片去掉末组多出的列。
        weight = self.weight_q.float() * scales[:, :self.in_features]
        # 构造完整 BF16 权重矩阵，供下面的 F.linear 使用。
        return weight.to(torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.bfloat16:
            if (x.device.type == "cuda" and torch.is_autocast_enabled("cuda")
                    and torch.get_autocast_dtype("cuda") == torch.bfloat16):
                x = x.to(torch.bfloat16)
            else:
                raise TypeError(f"INT8 stored BF16 Linear requires BF16 input, got {x.dtype}")
        # 每次调用 forward 都会执行上面的权重还原。
        return F.linear(x, self.dequant_weight(), self.bias)
```

例如 `N=K=4096`，仅这一份完整的 BF16 临时权重就有 `4096 × 4096 × 2 / 2²⁰ = 32 MiB`。真正的峰值还受 FP32 中间张量、分配器复用和张量生命周期影响。不能把这 32 MiB 直接当作开启 W8A8 后的实测显存收益。

### 2.2 改后，同一份权重有两个计算入口

保留了原来的类型校验与 BF16 路径，只在调用 `F.linear` 之前增加分支。注意传给新函数的第二个参数是原始 `weight_q`，没有先调用 `dequant_weight()`。

[hymm/models/dit/modules/int8_stored_bf16_linear.py，第 89–99 行](hymm/models/dit/modules/int8_stored_bf16_linear.py#L89-L99)

```python
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.bfloat16:
            if (x.device.type == "cuda" and torch.is_autocast_enabled("cuda")
                    and torch.get_autocast_dtype("cuda") == torch.bfloat16):
                x = x.to(torch.bfloat16)
            else:
                raise TypeError(f"INT8 stored BF16 Linear requires BF16 input, got {x.dtype}")
        # 开关属于每一个线性层实例，所以同一个模型可以混用两种路径。
        if self.use_w8a8:
            # 仅在选择新路径时导入 Triton 实现。
            from .int8_group_gemm import group128_linear
            # x 仍是 BF16，权重已是 INT8，缩放表沿用 checkpoint 中的 FP32 数据。
            return group128_linear(x, self.weight_q, self.weight_scale, self.bias)
        # 开关关闭时保持原算法。
        return F.linear(x, self.dequant_weight(), self.bias)
```

### 2.3 谁能进入新分支

模型先根据权重清单替换一部分 `nn.Linear`。这段是项目已有逻辑，决定哪些层拥有 INT8 权重。某些转换版本会保留小型相机投影为 BF16，实际名单以你加载的文件为准。

[hymm/models/dit/modules/int8_stored_bf16_linear.py，第 285–295 行](hymm/models/dit/modules/int8_stored_bf16_linear.py#L285-L295)

```python
    layers = {name: list(module.weight.shape) for name, module in model.named_modules()
              if isinstance(module, nn.Linear)}
    if any(name not in layers or shape != layers[name]
           for name, shape in manifest["layers"].items()):
        raise ValueError("W8/BF16 layer names/shapes do not match model Linear modules")
    # Converted checkpoints may keep small camera projections in BF16.
    # Every omitted Linear remains an ordinary, strictly checked tensor.
    # 只遍历 manifest 声明的层，未声明的层保持原类型。
    for name in manifest["layers"]:
        original = model.get_submodule(name)
        parent, _, leaf = name.rpartition(".")
        # 保留原模块路径，替换该路径上的对象。
        setattr(model.get_submodule(parent), leaf, Int8StoredBF16Linear(original))
```

随后新增的选择函数只给这些对象设置布尔标记。`all_linear` 的范围由对象类型限定，`img_mlp` 还要额外通过名字过滤。

[hymm/models/dit/modules/int8_stored_bf16_linear.py，第 102–116 行](hymm/models/dit/modules/int8_stored_bf16_linear.py#L102-L116)

```python
def configure_w8a8(model, scope, *, compiled=False):
    """Select existing W8 layers without changing buffers or state_dict keys."""
    if scope not in ("none", "img_mlp", "all_linear"):
        raise ValueError("inference.dit_w8a8 must be none, img_mlp or all_linear")
    # 编译缓存路径会直接取得权重张量，可能绕过 forward，当前实现拒绝混用。
    if compiled and scope != "none":
        raise ValueError("dit_w8a8 requires inference.torch_compile=false")
    # 只收集已加载为 W8 的层。
    layers = {name: layer for name, layer in model.named_modules()
              if isinstance(layer, Int8StoredBF16Linear)}
    # 使用完整模块路径的后缀匹配，避免误选文本 MLP。
    selected = {name for name in layers if scope == "all_linear" or
                (scope == "img_mlp" and name.endswith(("img_mlp.fc1", "img_mlp.fc2")))}
    if scope != "none" and not selected:
        raise ValueError(f"dit_w8a8={scope} matched no INT8 DiT layers")
    for name, layer in layers.items():
        # 标记存在 Python 对象上，不会改写权重文件。
        layer.use_w8a8 = name in selected
    return len(selected)
```

在 [nomas_cpt.py](hymm/models/dit/nomas_cpt.py#L1330-L1382) 可以对照两种调用。普通路径调用模块本身，编译缓存路径存在 `linear_weight(self.img_attn_q)` 这样的写法，而 [linear_weight](hymm/models/dit/modules/int8_stored_bf16_linear.py#L119-L122) 对 W8 层直接调用 `dequant_weight()`。这解释了当前为什么要求 `inference.torch_compile=false`。Triton 自身仍然会编译内核。

| 选择 | 会走 W8A8 的层 | 仍走原路径的部分 |
|---|---|---|
| `none` | 无 | 全部 W8 层按原 W8A16 计算 |
| `img_mlp` | 已是 W8 的 `img_mlp.fc1`、`img_mlp.fc2` | 其他投影和文本 MLP 等 |
| `all_linear` | 所有经过上述筛选、实际调用其 forward 的 W8 层 | 普通 BF16 层、注意力的 QKᵀ 与 AV、KV 缓存读写等 |

Q 投影和 Attention 的关系很容易混淆。`Q = X @ Wq.T` 中的 Wq 是模型权重，符合条件时可以走 Group128。接着计算 `Q @ K.T` 时，K 是随输入变化的特征，不属于权重文件中的线性层。这次修改没有替换后一步。

### 2.4 新增的 Python 入口，先分配空间再发起两次计算

`fn[grid](...)` 是 Triton 的启动方式。一次启动能同时派出很多个 program，每个 program 处理一小块数据。`grid` 决定派出多少个 program，`tl.program_id` 告诉每个 program 它负责哪一块。program 数量与报告中的 kernel 调用次数是两个不同的量。

[hymm/models/dit/modules/int8_group_gemm.py，第 51–75 行](hymm/models/dit/modules/int8_group_gemm.py#L51-L75)

```python
def group128_linear(x, weight, scales, bias=None):
    """Quantize activations per token/group, then fuse INT8 dot, scales and bias."""
    n, k = weight.shape
    # 向上取整。例如 K=130 时分两组，第二组只有两个有效元素。
    groups = triton.cdiv(k, 128)
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.shape[-1] != k:
        raise ValueError("W8A8 expects CUDA BF16 activations with matching input dimension")
    if (weight.dtype != torch.int8 or scales.dtype != torch.float32
            or scales.shape != (n, groups) or (bias is not None and bias.shape != (n,))):
        raise ValueError("Invalid INT8 weight, FP32 group scales or bias")
    # 下面直接按行主序算地址，因此要求参数连续且同卡。
    if any(t.device != x.device or not t.is_contiguous()
           for t in (weight, scales, bias) if t is not None):
        raise ValueError("W8A8 requires contiguous parameters on the activation device")
    # 合并 batch、序列等前导维度，最后一维始终为 K。
    m = x.numel() // k
    # 沿用 x 的 BF16 类型和设备，只替换最后一维。
    out = x.new_empty((*x.shape[:-1], n))
    if not m:
        return out
    with torch.cuda.device(x.device):
        # q 保存量化后的激活。这里没有申请 BF16 的完整权重矩阵。
        q = torch.empty((m, k), dtype=torch.int8, device=x.device)
        # xs 比 q 小得多，每组只存一个 FP32 值。
        xs = torch.empty((m, groups), dtype=torch.float32, device=x.device)
        # 第一轮，每一行的每一个 128 元素分组派一个 program。
        _quantize128[(m * groups,)](x.contiguous(), q, xs, k, groups, num_warps=1)
        # 输出块按 16 或 64 行、64 列划分。和每组 128 个输入特征分开设置。
        bm, bn = (16 if m <= 16 else 64), 64
        grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
        # 第二轮，每个 program 负责一块输出，并在内部遍历所有 K 组。
        _gemm128[grid](q, weight, xs, scales, bias, out, m, n, k, bm, bn,
                       num_warps=4, num_stages=2)
    return out
```

### 2.5 第一个内核 _quantize128，把刚刚产生的 x 转成 INT8

[hymm/models/dit/modules/int8_group_gemm.py，第 12–25 行](hymm/models/dit/modules/int8_group_gemm.py#L12-L25)

```python
@triton.jit
def _quantize128(X, Q, S, K: tl.constexpr, GROUPS: tl.constexpr):
    # One program per token/group. A partial group never reads the next row.
    # 把二维的 (行号, 组号) 压成一个编号。索引用 64 位，避免大张量地址溢出。
    idx = tl.program_id(0).to(tl.int64)
    # 取余得组号。arange 同时产生组内的 128 个列号。
    col = (idx % GROUPS) * 128 + tl.arange(0, 128)
    # 整除得行号，用 行号 × 行宽 + 列号 定位元素。
    offset = (idx // GROUPS) * K + col
    # 越界位置读成 0，防止最后一组跨到下一行。
    value = tl.load(X + offset, col < K, other=0.).to(tl.float32)
    # 组内只留下一个最大绝对值。
    peak = tl.max(tl.abs(value), axis=0)
    # 全零组使用 1，避免除零，量化值仍全是 0。
    scale = tl.where(peak > 0., peak / 127., 1.)
    # Avoid fast reciprocal rounding a half-integer across the quantization boundary.
    # 先计算绝对值对应的整数幅度，除法使用指定舍入，降低边界误差。
    normalized = tl.div_rn(tl.abs(value) * 127., tl.where(peak > 0., peak, 1.))
    # 绝对值加半再向下取整，最后限幅到 127。
    mag = tl.minimum(127., tl.floor(normalized + 0.5))
    # 恢复正负号，正负半整数都向远离零的方向取整。
    tl.store(Q + offset, tl.where(value < 0., -mag, mag).to(tl.int8), col < K)
    # scale 单独保存，下一轮矩阵乘法还需要它。
    tl.store(S + idx, scale)
```

例如 `K=130`、`GROUPS=2`、`idx=3`，整除得到第 1 行，取余得到第 1 组，列号为 128～255。只有 128、129 两列应该参与计算。代码同时约束读取和写回，避免后一行数据被误读或覆盖。

### 2.6 第二个内核 _gemm128，真正做 INT8 点积

先认清三个维度。`rows` 在 M 上选输入行，`cols` 在 N 上选输出通道，`k` 在 K 上选一段共同参与点积的特征。`[:, None]` 把向量变成列，`[None, :]` 把向量变成行，两者相加可以一次生成整块地址，相乘可以一次生成整块系数。

[hymm/models/dit/modules/int8_group_gemm.py，第 28–48 行](hymm/models/dit/modules/int8_group_gemm.py#L28-L48)

```python
@triton.jit
def _gemm128(Q, W, XS, WS, Bias, Out, M, N: tl.constexpr, K: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr):
    # 二维网格的第一个坐标负责输出的行。
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    # 第二个坐标负责输出的列。
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    groups = tl.cdiv(K, 128)
    # 每个 program 保留一个 BM × BN 的 FP32 累加块。
    acc = tl.full((BM, BN), 0., tl.float32)
    for g in range(groups):
        # 这一轮只看第 g 组的 128 个特征。
        k = g * 128 + tl.arange(0, 128)
        # 加载形状 [BM,128] 的 INT8 激活。
        a = tl.load(Q + rows[:, None] * K + k[None, :],
                    (rows[:, None] < M) & (k[None, :] < K), other=0)
        # 加载形状 [BN,128] 的 INT8 权重，权重文件按输出通道存行。
        b = tl.load(W + cols[:, None] * K + k[None, :],
                    (cols[:, None] < N) & (k[None, :] < K), other=0)
        # 转置后做 [BM,128] @ [128,BN]，每个位置得到一个 INT32 部分和。
        dot = tl.dot(a, tl.trans(b), out_dtype=tl.int32)
        # BM 个输入行分别取一个激活系数。
        sx = tl.load(XS + rows * groups + g, rows < M, other=0.)
        # BN 个输出通道分别取一个权重系数。
        sw = tl.load(WS + cols * groups + g, cols < N, other=0.)
        # 外积形成 [BM,BN] 系数矩阵，恢复本组数值并累加。
        acc += dot.to(tl.float32) * (sx[:, None] * sw[None, :])
    # 所有组算完才加一次 bias。
    if Bias is not None:
        acc += tl.load(Bias + cols, cols < N, other=0.).to(tl.float32)[None, :]
    # Out 的元素类型由上层分配决定，写入时转换到 BF16。
    tl.store(Out + rows[:, None] * N + cols[None, :], acc,
             (rows[:, None] < M) & (cols[None, :] < N))
```

只看 `acc += ...` 这一行就能看出优化和代价。完整的 BF16 权重还原被省去，组缩放被并入矩阵乘法内核。新增的代价包括量化激活、写入再读取 `q` 和 `xs`、逐组加载系数及浮点乘加。矩阵较小或者耗时主要来自通信时，端到端 FPS 完全可能没有提高。

<a id="vae"></a>

## 3. PixelUMM 如何直接使用已有的 FP8 权重

### 3.1 原来就有 FP8，为什么还要写这一套

先区分两个对照。实验第 1、2 组的 PixelUMM 使用普通 BF16 权重。代码移植时面对的另一个问题是，项目**已经能读取预量化 FP8 文件**，原来可以选择 DeepGEMM 或 CUTLASS。新实现增加了第三个执行后端。比较 BF16 和 Triton FP8 能说明切换整条路径后的效果，无法单独证明 Triton 比 DeepGEMM 快。

下面是改动前 DeepGEMM 的调用路径。`_quantize` 接收的是输入激活。原文件已针对设备主版本号 ≥ 10 的分支传入 `disable_ue8m0_cast=True`，这段并非本次新增。

`ae2a2fb^:hymm/models/vae/pixelumm_decoder/fp8.py:19–38`

```python
def _quantize(x):
    import deep_gemm
    # 沿用 DeepGEMM 的激活量化工具。
    return deep_gemm.utils.per_token_cast_to_fp8(x, False)


_compiled_quantize = torch.compile(_quantize, mode="default", fullgraph=True, dynamic=False)


@torch.library.custom_op("hymm_pixelumm_fp8::linear", mutates_args=())
def _linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    import deep_gemm
    # qx 包含低精度激活及其缩放信息。
    qx = _compiled_quantize(x)
    output = torch.empty((x.shape[0], weight.shape[0]), device=x.device, dtype=torch.bfloat16)
    # Serialized scales are FP32; Blackwell's UE8M0 conversion can produce NaNs.
    # 这条分支仍会进入外部库的 GEMM 实现。
    if torch.cuda.get_device_capability(x.device)[0] >= 10:
        # 关闭该次调用的 UE8M0 转换，不等于绕过后端的一切限制。
        deep_gemm.fp8_gemm_nt(qx, (weight, scale), output, disable_ue8m0_cast=True)
    else:
        deep_gemm.fp8_gemm_nt(qx, (weight, scale), output)
    _calls[(x.device.index, x.shape[0], x.shape[1], weight.shape[0])] += 1
    return output
```

UE8M0 是一种只用指数表示缩放系数的格式，表达的正值按 2 的幂分布，参见 [NVIDIA Transformer Engine 的 E8M0 说明](https://docs.nvidia.com/deeplearning/transformer-engine/api/common.html)。这里 checkpoint 提供的是 FP32 缩放表。新 Triton 路径直接读取 FP32 系数，计算中没有要求先转成 UE8M0。原先看到的 `Unknown recipe` 仅凭报错文本无法定位到具体版本和断言分支。即便 Python 入口允许设备通过，实际 GEMM 仍需后端支持该输入组合。新增路径绕开了这次 DeepGEMM 调用，没有修改外部库或删除它的断言。

### 3.2 原来的 forward 直接绑定 _linear，改后让子类选择实现

**改前**。不论是谁调用这个方法，下面的模块级 `_linear` 都指向上方的 DeepGEMM 函数。

`ae2a2fb^:hymm/models/vae/pixelumm_decoder/fp8.py:95–96`

```python
        # 把所有前导维度展成 M，在二维矩阵上做 GEMM。
        output = _linear(x.reshape(-1, x.shape[-1]).contiguous(), self.fp8_weight, self.fp8_scale)
        return output.reshape(*x.shape[:-1], self.fp8_weight.shape[0])
```

**改后**。基类把原来的函数存为静态属性，`forward` 经由 `self.linear_op` 查找实现。`staticmethod` 避免 Python 把模块对象当成额外的第一个实参。子类只需覆盖这一处，就能沿用输入检查、形状恢复和权重搬运。

[hymm/models/vae/pixelumm_decoder/fp8.py](hymm/models/vae/pixelumm_decoder/fp8.py) · `ae2a2fb`

```diff
@@ -45,4 +45,6 @@ def _linear_fake(x, weight, scale):

 class FP8Linear(nn.Module):
+    linear_op = staticmethod(_linear)
+
     def __init__(self, linear, quantized=None):
         super().__init__()
@@ -93,5 +95,5 @@ class FP8Linear(nn.Module):
                 raise TypeError("PixelUMM FP8 requires BF16 CUDA autocast")
             x = x.to(torch.bfloat16)
-        output = _linear(x.reshape(-1, x.shape[-1]).contiguous(), self.fp8_weight, self.fp8_scale)
+        output = self.linear_op(x.reshape(-1, x.shape[-1]).contiguous(), self.fp8_weight, self.fp8_scale)
         return output.reshape(*x.shape[:-1], self.fp8_weight.shape[0])
```

[hymm/models/vae/pixelumm_decoder/triton_fp8.py，第 79–85 行](hymm/models/vae/pixelumm_decoder/triton_fp8.py#L79-L85)

```python
class TritonFP8Linear(FP8Linear):
    """Share the serialized loader, dtype-preserving offload and BF16 checks."""

    # 这里的 _linear 定义在 triton_fp8.py，和 fp8.py 中的同名函数不同。
    linear_op = staticmethod(_linear)

    # 禁止走普通构造器，避免误用基类里依赖 DeepGEMM 的在线权重量化流程。
    def __init__(self, *args, **kwargs):
        raise TypeError("Use TritonFP8Linear.from_quantized with serialized PixelUMM weights")
```

### 3.3 文件里的哪些权重被换成了 Triton 模块

先由 `loader.py` 确认只开一个后端，`autoencoder.py` 识别文件元数据，再由下面的函数按清单安装。这里新增的关键代码只有 `elif backend == "triton"` 和它下面的一行。其余验证和目标层范围来自原实现。

[hymm/models/vae/pixelumm_decoder/prequantized.py，第 27–65 行](hymm/models/vae/pixelumm_decoder/prequantized.py#L27-L65)

```python
def install_serialized_fp8(decoder, state, metadata, backend):
    if backend == "cutlass":
        from .cutlass_fp8 import CutlassFP8Linear as linear_class
    elif backend == "deepgemm":
        from .fp8 import FP8Linear as linear_class
    # 导入子类并让下面统一的安装逻辑使用它。
    elif backend == "triton":
        from .triton_fp8 import TritonFP8Linear as linear_class
    else:
        raise ValueError("Unsupported serialized PixelUMM FP8 backend: " + str(backend))

    # 核对单文件格式、块大小、权重和系数的数据类型。
    if (metadata.get("format") != FORMAT or metadata.get("block_size") != "128"
            or metadata.get("weight_dtype") != "float8_e4m3fn"
            or metadata.get("scale_dtype") != "float32"):
        raise ValueError("Unsupported PixelUMM FP8 checkpoint metadata")
    # 每个解码层精确选择五个投影。
    targets = [
        f"layers.{i}.{name}"
        for i in range(len(decoder.layers))
        for name in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
                     "attn.q_proj", "attn.o_proj")
    # 声明的层名、数量必须与实际目标匹配，避免只换了部分层。
    ]
    declared = json.loads(metadata.get("quantized_source_keys", "[]"))
    expected = {"decoder." + name + ".weight" for name in targets}
    if (set(declared) != expected or len(declared) != len(expected)
            or int(metadata.get("quantized_layers", -1)) != len(targets)):
        raise ValueError("Incomplete or incompatible PixelUMM FP8 layer manifest")
    for name in targets:
        linear = decoder.get_submodule(name)
        # 下面的 FP8 内核没有 bias 参数，遇到带偏置层就拒绝。
        if not isinstance(linear, torch.nn.Linear) or linear.bias is not None:
            raise ValueError("Expected a bias-free PixelUMM linear: " + name)
        # 取出文件中已有的 FP8 权重和系数，不做第二次权重量化。
        module = linear_class.from_quantized(
            state[name + ".fp8_weight"], state[name + ".fp8_scale"],
            linear.weight.shape,
        )
        parent, _, leaf = name.rpartition(".")
        # 在原路径上装回子类实例，外层模型调用方式保持不变。
        setattr(decoder.get_submodule(parent), leaf, module)
    for key, tensor in state.items():
        if not key.endswith((".fp8_weight", ".fp8_scale")) and tensor.dtype != torch.bfloat16:
            raise ValueError("Expected BF16 unquantized tensor: " + key)
    decoder._prequantized_fp8_backend = backend
```

| PixelUMM 层 | 用新 FP8 内核吗 | 这一层的工作 |
|---|---|---|
| `mlp.gate_proj`、`mlp.up_proj` | 是 | 产生门控分支与特征分支 |
| `mlp.down_proj` | 是 | 把中间特征投影回输出维度 |
| `attn.q_proj`、`attn.o_proj` | 是 | 生成查询、投影注意力输出 |
| `attn.k_proj`、`attn.v_proj` | 否 | 保留 BF16，与文件定义的目标清单一致 |
| 注意力内积、归一化、其余边界层 | 否 | 不在五个目标投影里 |

为什么禁止调用构造器却仍能创建子类？看下面原有的 `from_quantized`。它是类方法，当 `linear_class` 指向 `TritonFP8Linear` 时，`cls` 就是子类。`cls.__new__` 创建对象，随后只初始化 `nn.Module` 的基础结构，把已经量化好的两个张量注册到这个对象上。

[hymm/models/vae/pixelumm_decoder/fp8.py，第 60–84 行](hymm/models/vae/pixelumm_decoder/fp8.py#L60-L84)

```python
    @classmethod
    def from_quantized(cls, weight, scale, expected_shape):
        """Load the shared single-file format without retaining BF16 weights."""
        from .prequantized import validate_serialized_tensors

        # 检查权重和 scale 的形状与类型，再创建指定子类。
        validate_serialized_tensors(weight, scale, expected_shape)
        module = cls.__new__(cls)
        nn.Module.__init__(module)
        # buffer 随模型搬运，推理时不需要梯度。
        module.register_buffer("fp8_weight", weight.contiguous())
        module.register_buffer("fp8_scale", scale.contiguous())
        return module.eval()

    def _apply(self, fn, recurse=True):
        # Avoid casting full FP8 buffers during dtype/device/offload moves.
        # Legacy instances also have BF16 parameters; serialized ones do not.
        # 暂时取出两个特殊精度的缓冲，避免统一转 BF16 时把它们也转换。
        buffers = {name: self._buffers.pop(name) for name in ("fp8_weight", "fp8_scale")}
        try:
            super()._apply(fn, recurse)
            for name, tensor in buffers.items():
                target = fn(torch.empty(0, device=tensor.device, dtype=tensor.dtype))
                # 只跟随目标设备，保留 FP8 权重和 FP32 系数各自的 dtype。
                self._buffers[name] = tensor.to(device=target.device)
        except Exception:
            self._buffers.update(buffers)
            raise
        return self
```

`vae_cpu_offload` 控制权重何时搬到显卡，`triton_fp8` 控制搬到显卡后使用哪个计算后端。两者可以独立变化。启用卸载时观察到的加速可能来自减少数据搬运，也可能来自计算变化，需要配合同一卸载设置下的模块耗时判断。

### 3.4 外层入口如何把两个 Triton 内核串起来

下面的 `custom_op` 是 PyTorch 看见的一个操作。真正发给 GPU 的工作分为量化和 GEMM。`register_fake` 仅提供张量形状、类型和设备推导，在图分析阶段不需要计算任何数值。它不能保证某个设备一定能编译或运行真实内核。

[hymm/models/vae/pixelumm_decoder/triton_fp8.py，第 51–76 行](hymm/models/vae/pixelumm_decoder/triton_fp8.py#L51-L76)

```python
@torch.library.custom_op("hymm_pixelumm_triton_fp8::linear", mutates_args=())
def _linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    n, wk = weight.shape
    # 这里要求 K、N 都能被 128 整除，因此内核可省去 K、N 尾块掩码。
    if (not x.is_cuda or x.dtype != torch.bfloat16 or wk != k or k % 128 or n % 128
            or weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.float32
            # 每个 128 × 128 权重块只对应一个 FP32 值。
            or scale.shape != (n // 128, k // 128)
            or any(t.device != x.device or not t.is_contiguous() for t in (x, weight, scale))):
        raise ValueError("Expected contiguous CUDA BF16 inputs, E4M3 weights and FP32 128x128 scales")
    # 这是本项目设置的最低设备检查。通过后仍依赖本机的 Triton 编译环境。
    if torch.cuda.get_device_capability(x.device) < (8, 9):
        raise RuntimeError("PixelUMM Triton FP8 requires SM89 or newer")
    out = x.new_empty((m, n))
    if m:
        with torch.cuda.device(x.device):
            # q 和输入同形状，类型换成 E4M3。
            q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
            # 激活仍是每行每 128 个元素一个系数。
            xs = x.new_empty((m, k // 128), dtype=torch.float32)
            # 先把当前输入量化一次。
            _vae_fp8_quantize[(m * (k // 128),)](x, q, xs, num_warps=1)
            bm, bn = (16 if m <= 16 else 64), 64
            # 把输出矩阵的二维块编号压成一维，在内核里重新解码。
            _vae_fp8_gemm[(triton.cdiv(m, bm) * (n // bn),)](
                q, weight, xs, scale, out, m, n, k, bm, bn, num_warps=4, num_stages=2)
    return out


@_linear.register_fake
def _linear_fake(x, weight, scale):
    # 返回形状 [M,N] 的占位张量，继承 x 的 BF16 类型。
    return x.new_empty((x.shape[0], weight.shape[0]))
```

### 3.5 第一个内核 _vae_fp8_quantize，为什么除以 448

[hymm/models/vae/pixelumm_decoder/triton_fp8.py，第 14–22 行](hymm/models/vae/pixelumm_decoder/triton_fp8.py#L14-L22)

```python
@triton.jit
def _vae_fp8_quantize(X, Q, S):
    # 每个 program 处理连续 128 个输入。
    group = tl.program_id(0).to(tl.int64)
    # K 整除 128 且输入连续，所以不需要跨行修正。
    offsets = group * 128 + tl.arange(0, 128)
    values = tl.load(X + offsets).to(tl.float32)
    # 峰值设下限，全零组也会得到正的缩放系数。
    peak = tl.maximum(tl.max(tl.abs(values), axis=0), 1e-4)
    # 把这一组的峰值映射到本实现使用的 E4M3 有限正上界 448。
    scale = peak / 448.0
    # 限制范围后转成浮点编码，不采用 INT8 那种整数四舍五入。
    tl.store(Q + offsets, tl.clamp(values / scale, -448.0, 448.0).to(tl.float8e4nv))
    # 保存 FP32 scale，后面用它恢复点积的数值范围。
    tl.store(S + group, scale)
```

关于 448 的来源可对照 [NVIDIA cuDNN 对 E4M3 量化因子的说明](https://docs.nvidia.com/cudnn/developer/graph-api/)。本项目直接用 FP32 系数，没有取整到 2 的幂。例如一组输入的最大绝对值为 7，scale 就是 `7/448 = 1/64`。组内的 3.5 除以 scale 得到 224，解码时乘回 1/64 得到 3.5。这里特意选了能精确表示的值。普通输入在转 E4M3 时会发生舍入，BF16 输出无法补回已经丢失的信息。

### 3.6 第二个内核 _vae_fp8_gemm，为什么 sw 只读一次

把 `BN=64` 和权重分块 `128×128` 放在一起看。第 0 块输出覆盖通道 0～63，第 1 块覆盖 64～127，这两块在同一 K 组上共享一个权重系数。第 2 块覆盖 128～191，开始使用下一行系数。当前分块边界恰好对齐，因此一个输出块只需要一个标量 `sw`。

[hymm/models/vae/pixelumm_decoder/triton_fp8.py，第 25–48 行](hymm/models/vae/pixelumm_decoder/triton_fp8.py#L25-L48)

```python
@triton.jit
def _vae_fp8_gemm(Q, W, XS, WS, Y, M, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr):
    # Group nearby row tiles for reuse of the same weight tile in L2.
    # pid 是一维编号，每个编号对应一个输出块。
    pid = tl.program_id(0)
    # 一行输出块共有 N/BN 列。
    width = N // BN
    # 以 8 个行块为一组安排计算。
    start = (pid // (8 * width)) * 8
    # 最后一组可能不足 8 行块，按实际数量重新编号。
    height = tl.minimum(8, tl.cdiv(M, BM) - start)
    local = pid % (8 * width)
    # 先改变行块，再改变列块，使相邻任务有机会复用相同权重。
    rows = (start + local % height).to(tl.int64) * BM + tl.arange(0, BM)
    block_n = local // height
    cols = block_n * BN + tl.arange(0, BN)
    # 入口已保证 K 整除 128。
    groups = K // 128
    acc = tl.full((BM, BN), 0., tl.float32)
    for g in range(groups):
        offsets = g * 128 + tl.arange(0, 128)
        # 只有 M 可能剩下尾行，越界位置补 0。
        a = tl.load(Q + rows[:, None] * K + offsets[None, :], rows[:, None] < M, other=0.)
        # 读入 [BN,128] 的 E4M3 权重块。
        w = tl.load(W + cols[:, None] * K + offsets[None, :])
        # 每个输入行一份 scale，所以 sx 是向量。
        sx = tl.load(XS + rows * groups + g, rows < M, other=0.)
        # BN divides 128, so the entire tile shares this weight scale.
        # 先定位权重块行，再定位第 g 组。sw 是一个标量。
        sw = tl.load(WS + (block_n * BN // 128) * groups + g)
        # FP8 输入，点积结果采用 FP32。
        partial = tl.dot(a, tl.trans(w), out_dtype=tl.float32)
        # 逐行乘 sx，整块乘同一个 sw，再累加到输出。
        acc += partial * sx[:, None] * sw
    # 所有 K 组做完才转 BF16，并屏蔽多余行。
    tl.store(Y + rows[:, None] * N + cols[None, :], acc.to(tl.bfloat16), rows[:, None] < M)
```

有人可能会把 `BN` 改成 256，期望一次算完更多输出。直接这样改会出错，因为同一个输出块将横跨两行权重系数，当前 `sw` 只读取其中一行。若要支持这种分块，需要同时改系数索引、广播和边界处理。DiT 的 `sw` 本来就是每列一个值，两份内核的限制因此不同。

<a id="refs"></a>

## 4. 参考了 vLLM 的哪些部分

两个新文件都是针对本仓库权重格式写的独立 Triton 实现。沿用的是分块点积、分组取系数和逐组缩放的数学方法。没有在模型里导入 vLLM、启动推理服务，也没有移植它的 KV Cache 管理、PagedAttention 或调度系统。可以按下面的函数名在固定版本的上游文档中展开源码核对。

| 本地实现 | 上游参考 | 项目中做出的具体选择 |
|---|---|---|
| `_quantize128`、`_gemm128` | [vLLM v0.15.1 · int8_utils.py](https://docs.vllm.ai/en/v0.15.1/api/vllm/model_executor/layers/quantization/utils/int8_utils/) 的 `_per_token_group_quant_int8`、`_w8a8_block_int8_matmul` 与 `apply_w8a8_block_int8_linear` | 权重组固定为 1×128，输出块宽独立取 64。每列取自己的系数，保留 K 尾部掩码、半整数舍入规则和可选偏置 |
| `_vae_fp8_quantize`、`_vae_fp8_gemm` | [vLLM v0.15.1 · fp8_utils.py](https://docs.vllm.ai/en/v0.15.1/api/vllm/model_executor/layers/quantization/utils/fp8_utils/) 的 `w8a8_triton_block_scaled_mm` 及其分块内核 | 固定 128×128 权重块和连续布局。BN=64 时每块只加载一个权重系数。输入动态量化为 E4M3，保留文件里的 FP32 系数 |
| 模型装载和运行 | [原有 DiT W8 加载器](hymm/models/dit/modules/int8_stored_bf16_linear.py) 与 [原有 PixelUMM FP8 类](hymm/models/vae/pixelumm_decoder/fp8.py) | 复用本项目的元数据校验、模型结构和设备搬运逻辑，在选中的线性层上替换计算入口 |

在上游 INT8 源码里找 `offs_bsn`，它根据输出通道和权重分组高度定位缩放表。把分组高度设为 1，系数行号等于输出通道编号。再看本地 `_gemm128` 的 `cols * groups + g`，这正是相同索引在连续内存中的写法。这个推导只说明数学布局对应，不能由此断定上游默认的 launch 配置适合本模型。

<a id="check"></a>

## 5. 怎样验证实现和性能

### 5.1 用原生 Python 复现两个内核的系数索引

以下教学示例用列表模拟已量化的数值，真实组长仍为 128。为了只检查地址和缩放，示例故意给两条路径相同的点积输入，同时令不同系数行的值不同。这样一旦把两种索引写反，断言就会失败。它不模拟浮点舍入，也不测性能。

```python
from math import isclose

def one_output(qx, qw, sx, sw, n, block_n):
    # qx 是选中的一行激活，qw 是选中的一个输出通道的权重。
    total = 0.0
    for g in range(len(sx)):
        lo = g * 128
        hi = min(lo + 128, len(qx))
        partial = sum(qx[k] * qw[k] for k in range(lo, hi))
        total += partial * sx[g] * sw[n // block_n][g]
    return total

qx, qw = [1] * 256, [1] * 256  # 两个部分和都是 128
sx = [0.5, 0.25]
dit_ws = [[1.0, 1.0] for _ in range(256)]
dit_ws[150] = [2.0, 4.0]        # DiT 通道 150 有自己的系数
vae_ws = [[1.0, 1.0], [3.0, 5.0]]  # VAE 通道 128~255 共享第二行
dit = one_output(qx, qw, sx, dit_ws, 150, 1)
vae = one_output(qx, qw, sx, vae_ws, 150, 128)
assert isclose(dit, 256)  # 128 × 0.5 × 2 + 128 × 0.25 × 4
assert isclose(vae, 352)  # 128 × 0.5 × 3 + 128 × 0.25 × 5
print(dit, vae)
```

真正在 GPU 上验算时应分两步。先固定相同的低精度输入和系数，用 FP32 显式还原后做参考矩阵乘法，检查新内核的输出误差，重点测试全零组、跨 128 的通道和尾部。再把低精度路径与原始 BF16 路径比较，测新增量化误差。第一步若失败，应先查索引、缩放或舍入；直接对比两段生成视频难以定位到哪一层算错。

### 5.2 从开关走到实际调用

```text
benchint8.py / benchint8vae.py / benchseq.py
  └─ bench3.py 组织实验并构造参数
     ├─ inference.dit_w8a8
     │  └─ pipeline/base.py → configure_w8a8 → Int8StoredBF16Linear.forward
     │     ├─ none 或该层未选中 → dequant_weight → F.linear
     │     └─ 选中 → group128_linear → _quantize128 → _gemm128
     └─ model.vae.triton_fp8 + model.vae.checkpoint
        └─ loader.py → autoencoder.py → install_serialized_fp8
           └─ TritonFP8Linear → 继承的 forward → self.linear_op
              └─ _vae_fp8_quantize → _vae_fp8_gemm
```

普通推理配置使用 `inference.dit_weight_quantization=int8` 加载 W8 权重，`inference.dit_w8a8=none|img_mlp|all_linear` 三选一。启用新计算时保持 `inference.torch_compile=false`。VAE 走 Triton 时只开 `model.vae.triton_fp8=true`，另外两个 FP8 后端关闭，`model.vae.checkpoint` 指向带 `pixelumm_fp8_bf16_single_v1` 元数据的文件。普通 YAML 默认不打开这两项。BenchINT8VAE 新实验的 FP8 组默认选择 Triton，旧实验续跑沿用已保存后端。

在 DiT 日志里搜索 `DiT W8A8 group=128`，可以看到选择范围和层数。VAE 搜索 `PixelUMM Triton FP8`。日志证明装载和选择成功，执行情况要到 operators 轮的 Trace 中检查。某张卡没有分配解码窗口时，可能完全没有 VAE 内核调用。

### 5.3 报告里怎样判断哪种修改起作用

[BenchINT8VAE 默认四组](BENCHINT8VAE.md) 的编号如下。不同目录先核对配置，特别是旧实验可能使用 DeepGEMM。固定输入、种子和去噪步数有助于比较，但量化本身会改变数值，不能承诺视频逐像素相同。

| Case | DiT | VAE | 可做的比较 |
|---|---|---|---|
| 1 | W8A16 | BF16 | 共同基准 |
| 2 | W8A8 | BF16 | 1 → 2 只切换 DiT 计算 |
| 3 | W8A16 | Triton FP8 | 1 → 3 只切换 VAE 路径 |
| 4 | W8A8 | Triton FP8 | 3 → 4 看 DiT，2 → 4 看 VAE，1 → 4 只能看组合效果 |

```bash
# 已有结果时直接生成报告，目录替换成自己的实际路径
python report.py output/vae_triton
```

| 问题 | 去哪里看 | 可以得到的结论 |
|---|---|---|
| 整体是否变快 | `report/quant_gains.csv` 的 `speedup` | 目标 FPS ÷ 基准 FPS，大于 1 才是加速 |
| 哪个模块有收益 | `dit_cache_speedup`、`vae_speedup` | 分别取基准与目标的模块独占秒数之比，包含缓存或后处理，不能等同于纯 GEMM 加速比 |
| 量化激活用了多久 | `report/kernels.csv` 的 `quantize128_ms`、`vae_fp8_quantize_ms` | 各卡 operators 轮累计毫秒，除以对应总耗时可计算量化占比 |
| 矩阵乘法用了多久 | `gemm128_ms`、`vae_fp8_gemm_ms` | 每卡累计毫秒，包含融合到内核中的缩放。`_calls` 为调用次数，`_avg_us` 为每次平均微秒 |
| 为什么 KV 也有量化 | `_quantize_rows`、`_dequantize_rows` | 对应缓存写入与读取，独立于上述四个内核 |
| 为什么 none 的量化耗时是 0 | 对照 W8A16 原始 forward | 旧路径仍做权重反量化和 BF16 乘法。旧 Trace 的通用内核名不足以把这些操作逐层准确分离 |

要反驳“新算子一定更快”，只需找到输入可比、重复运行稳定、但目标 FPS 没有提升的配对。先检查是否实际调用了目标内核，再看模块耗时是否下降，最后检查其他模块、通信与卸载是否抵消收益。不能把八张卡的 GPU 累计时间相加当作生成延迟，也不能把 operators 轮的内核时间从 speed 轮墙钟时间中相减推算基线。

<a id="files"></a>

## 6. 逐文件改动索引与原始差异

下表按功能区分模型代码、实验控制和结果分析。两个核心提交是 `2e6b677` 和 `ae2a2fb`。前后相关提交还包括 `c5daaf0` 的 INT8 报告、`93f2615` 的原生 VAE 对照与 Trace 统计、`ff2799a` 的缓存和快速报告、`47f0f69` 的长短序列对照。控制实验和采集结果的代码不参与矩阵乘法。

| 文件 | 改动或职责 |
|---|---|
| [configs/config.yaml](configs/config.yaml) | 新增 `inference.dit_w8a8` 和 `model.vae.triton_fp8`，默认关闭 |
| [hymm/pipeline/base.py](hymm/pipeline/base.py) | 校验 W8 条件，按范围启用计算，记录层数。判断 VAE 预量化文件是否可直接在 CPU 装载时纳入 Triton |
| [int8_stored_bf16_linear.py](hymm/models/dit/modules/int8_stored_bf16_linear.py) | 增加实例开关、前向分支和选择函数。保留原反量化及既有文件校验 |
| [int8_group_gemm.py](hymm/models/dit/modules/int8_group_gemm.py) | 新文件。`group128_linear` 与两个 INT8 内核，正文 2.4～2.6 已覆盖全部计算函数 |
| [loader.py](hymm/models/vae/pixelumm_decoder/loader.py) | 三个 FP8 后端互斥，校验安装结果，打印命中层数 |
| [autoencoder.py](hymm/models/vae/pixelumm_decoder/autoencoder.py) | 允许预量化文件选 Triton，拒绝普通 BF16 文件走这条路径 |
| [prequantized.py](hymm/models/vae/pixelumm_decoder/prequantized.py) | 将 `triton` 分派到新类，复用已有五投影清单 |
| [fp8.py](hymm/models/vae/pixelumm_decoder/fp8.py) | 把原来的固定函数调用改为可被子类替换的静态属性，差异见 3.2 |
| [triton_fp8.py](hymm/models/vae/pixelumm_decoder/triton_fp8.py) | 新文件。子类、PyTorch 自定义操作及其 fake 实现、FP8 激活量化和矩阵乘法，正文 3.2～3.6 已覆盖 |
| [bench3.py](bench3.py) | 共享实验入口，检查参数、构造覆盖项、保存后端及续跑配置 |
| [benchint8.py](benchint8.py) | 用同一个 W8 模型选择不同计算范围，配置写入 `inference.dit_w8a8` |
| [benchint8vae.py](benchint8vae.py) | 校验 FP8 单文件路径和元数据，将 VAE 精度、后端及 DiT 计算范围组合成配对 |
| [benchseq.py](benchseq.py) | 继承两条路径，在长短输入内对照 Group128、INT8 KV 和稀疏注意力 |
| [quant_kernel_report.py](quant_kernel_report.py) | 解析逐卡 GPU Trace，按内核名统计调用次数、总时间、均值和量化占比 |
| [report.py](report.py) | 配对比较、汇总 CSV、总览和单个 Case 页面。新增收益表只读已有数据 |
| [BENCHINT8.md](BENCHINT8.md)、[BENCHINT8VAE.md](BENCHINT8VAE.md)、[BENCHSEQ.md](BENCHSEQ.md)、[输出说明](scripts/inference/BENCHMARK_OUTPUTS.md) | 参数、实验矩阵和结果目录说明 |
| [patches/README.md](patches/README.md)、[VAE 补丁](patches/hynomas-vae-fp8.patch) | 卸载和恢复 VAE Triton 后端。当前工作区的补丁保留报告统计功能 |

### 6.1 DiT 的配置和管线差异

下面均为 Git 原始差异。减号代表改前，加号代表改后，未标记的行给出上下文。两个新内核文件在原版本中都不存在，因此正文展示了完整计算函数，这里只补充已有文件如何接入。配置先进入 pipeline，再由 `configure_w8a8` 决定具体层，最后执行 2.2 的 forward。

[configs/config.yaml](configs/config.yaml) · `2e6b677`

```diff
@@ -354,4 +354,5 @@ inference:
   lora_adapter: null
   dit_weight_quantization: none  # int8 requires a validated W8 checkpoint
+  dit_w8a8: none  # none | img_mlp | all_linear (INT8 checkpoint, group 128, eager only)
   kv_cache_quantization: none   # none | int8 | qvg; compressed storage uses BF16 attention
   qvg_kv_cache:
```

[hymm/pipeline/base.py](hymm/pipeline/base.py) · `2e6b677`

```diff
@@ -83,5 +83,5 @@ class BasePipeline(nn.Module):

         from hymm.models.dit.modules.int8_stored_bf16_linear import (
-            load_w8_bf16_transformer, resolve_w8_bf16_checkpoint,
+            configure_w8a8, load_w8_bf16_transformer, resolve_w8_bf16_checkpoint,
         )

@@ -99,4 +99,7 @@ class BasePipeline(nn.Module):
         dit_device = torch.device("cpu") if dit_offload else device
         quantized = resolve_w8_bf16_checkpoint(args.inference, dit_model_path)
+        w8a8 = getattr(args.inference, "dit_w8a8", "none")
+        if w8a8 != "none" and not quantized:
+            raise ValueError("dit_w8a8 requires inference.dit_weight_quantization=int8")
         lora_adapter = getattr(args.inference, "lora_adapter", None)
         if quantized:
@@ -154,4 +157,7 @@ class BasePipeline(nn.Module):
         self.transformer.sparse_optim_counts = Counter()
         compile_cache = bool(getattr(args.inference, "torch_compile", False))
+        if w8a8 != "none":
+            count = configure_w8a8(self.transformer, w8a8, compiled=compile_cache)
+            logger.info(f"DiT W8A8 group=128 scope={w8a8} layers={count}")
         for block in getattr(self.transformer, "double_blocks", []):
             block.compile_cache_prepost = compile_cache
```

[hymm/models/dit/modules/int8_stored_bf16_linear.py](hymm/models/dit/modules/int8_stored_bf16_linear.py) · `2e6b677`

```diff
@@ -63,5 +63,7 @@ def quantize_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

 class Int8StoredBF16Linear(nn.Module):
-    """Only stores INT8 weight and FP32 scales; materializes BF16 per call."""
+    """Keep the checkpoint unchanged across BF16 and grouped INT8 compute."""
+
+    use_w8a8 = False

     def __init__(self, original: nn.Linear):
@@ -92,7 +94,27 @@ class Int8StoredBF16Linear(nn.Module):
             else:
                 raise TypeError(f"INT8 stored BF16 Linear requires BF16 input, got {x.dtype}")
+        if self.use_w8a8:
+            from .int8_group_gemm import group128_linear
+            return group128_linear(x, self.weight_q, self.weight_scale, self.bias)
         return F.linear(x, self.dequant_weight(), self.bias)


+def configure_w8a8(model, scope, *, compiled=False):
+    """Select existing W8 layers without changing buffers or state_dict keys."""
+    if scope not in ("none", "img_mlp", "all_linear"):
+        raise ValueError("inference.dit_w8a8 must be none, img_mlp or all_linear")
+    if compiled and scope != "none":
+        raise ValueError("dit_w8a8 requires inference.torch_compile=false")
+    layers = {name: layer for name, layer in model.named_modules()
+              if isinstance(layer, Int8StoredBF16Linear)}
+    selected = {name for name in layers if scope == "all_linear" or
+                (scope == "img_mlp" and name.endswith(("img_mlp.fc1", "img_mlp.fc2")))}
+    if scope != "none" and not selected:
+        raise ValueError(f"dit_w8a8={scope} matched no INT8 DiT layers")
+    for name, layer in layers.items():
+        layer.use_w8a8 = name in selected
+    return len(selected)
+
+
 def linear_weight(module: nn.Module) -> torch.Tensor:
     if isinstance(module, Int8StoredBF16Linear):
```

### 6.2 PixelUMM 的配置、装载和类选择差异

按从配置进入模型的顺序阅读。若只改 `autoencoder.py` 的准入条件，既没有注册新类，也没有切换实际 GEMM。下面各处分别解决后端识别、设备选择、文件格式和模块实例化。最后一步 `fp8.py` 的函数分派见 3.2。

[configs/config.yaml](configs/config.yaml) · `ae2a2fb`

```diff
@@ -144,4 +144,5 @@ model:
     encoder_checkpoint: null
     vae_precision: bf16
+    triton_fp8: false  # Serialized PixelUMM E4M3 weights with FP32 block scales.
     vae_tiling: false
     vae_encode_tile_size: -1
```

[hymm/pipeline/base.py](hymm/pipeline/base.py) · `ae2a2fb`

```diff
@@ -187,4 +187,5 @@ class BasePipeline(nn.Module):
         from hymm.models.vae.pixelumm_decoder.prequantized import is_prequantized_pixelumm
         fp8_enabled = (getattr(args.vae, "cutlass_fp8", False)
+                       or getattr(args.vae, "triton_fp8", False)
                        or getattr(args.vae, "deepgemm_fp8", False))
         pixelumm_load_on_cpu = pixelumm_offload and (
```

[hymm/models/vae/pixelumm_decoder/loader.py](hymm/models/vae/pixelumm_decoder/loader.py) · `ae2a2fb`

```diff
@@ -21,4 +21,9 @@ def _install_inference_optimizations(module, config, logger) -> None:
     Order matters: FP8 and CuTe replace submodules / forwards and must precede compilation.
     """
+    if _get(config, "triton_fp8", False):
+        if getattr(module, "_prequantized_fp8_backend", None) != "triton":
+            raise ValueError("Serialized PixelUMM backend does not match triton_fp8")
+        logger.info(f"PixelUMM Triton FP8: {module._prequantized_fp8_layers} MLP/Q/O linears, "
+                    "FP32 scales, K/V stay BF16")
     if bool(_get(config, "deepgemm_fp8", False)):
         from .fp8 import enable_deepgemm_fp8, find_fp8_checkpoint
@@ -83,6 +88,7 @@ def maybe_load_pixelumm_decoder(args, *, device, logger):
         return None

-    if bool(_get(config, "deepgemm_fp8", False)) and bool(_get(config, "cutlass_fp8", False)):
-        raise ValueError("Select only one FP8 backend: model.vae.deepgemm_fp8 or model.vae.cutlass_fp8")
+    backends = [name for name in ("deepgemm", "cutlass", "triton") if _get(config, name + "_fp8", False)]
+    if len(backends) > 1:
+        raise ValueError("Select only one FP8 backend: deepgemm_fp8, cutlass_fp8 or triton_fp8")

     from hymm.distributed.parallel_states import get_model_parallel_info
@@ -97,6 +103,5 @@ def maybe_load_pixelumm_decoder(args, *, device, logger):
         ],
         device=device,
-        fp8_backend=("cutlass" if _get(config, "cutlass_fp8", False) else
-                     "deepgemm" if _get(config, "deepgemm_fp8", False) else None),
+        fp8_backend=backends[0] if backends else None,
         local_attention_tile_pixels=int(_get(config, "local_attention_tile_pixels", 128)),
         denoising_step_list=[float(v) for v in steps],
```

[hymm/models/vae/pixelumm_decoder/autoencoder.py](hymm/models/vae/pixelumm_decoder/autoencoder.py) · `ae2a2fb`

```diff
@@ -221,6 +221,8 @@ class PixelUMMDCAELatentDecoder(nn.Module):
             metadata = handle.metadata() or {}
             prequantized = metadata.get("format") == "pixelumm_fp8_bf16_single_v1"
-            if prequantized and (fp8_backend not in ("cutlass", "deepgemm") or dtype != torch.bfloat16):
-                raise ValueError("Prequantized PixelUMM requires cutlass_fp8=true or deepgemm_fp8=true and BF16 compute")
+            if prequantized and (fp8_backend not in ("cutlass", "deepgemm", "triton") or dtype != torch.bfloat16):
+                raise ValueError("Serialized PixelUMM requires one FP8 backend and BF16 compute")
+            if fp8_backend == "triton" and not prequantized:
+                raise ValueError("Triton FP8 requires a serialized pixelumm_fp8_bf16_single_v1 checkpoint")
             for key in handle.keys():
                 if key.startswith("decoder."):
```

[hymm/models/vae/pixelumm_decoder/prequantized.py](hymm/models/vae/pixelumm_decoder/prequantized.py) · `ae2a2fb`

```diff
@@ -30,4 +30,6 @@ def install_serialized_fp8(decoder, state, metadata, backend):
     elif backend == "deepgemm":
         from .fp8 import FP8Linear as linear_class
+    elif backend == "triton":
+        from .triton_fp8 import TritonFP8Linear as linear_class
     else:
         raise ValueError("Unsupported serialized PixelUMM FP8 backend: " + str(backend))
```

### 6.3 实验脚本怎样传入开关

以下先看两个当前入口。第一个直接沿用父类的所有实验设置，只追加 DiT 计算范围。第二个先取得上述结果，再根据本组 VAE 格式设置后端和对应 checkpoint。

[benchint8.py，第 53–54 行](benchint8.py#L53-L54)

```python
    def options(self, args):
        # 保留父类的权重、KV、并行与卸载等参数。
        return {**super().options(args), "inference.dit_w8a8": self.compute}
```

[benchint8vae.py，第 71–81 行](benchint8vae.py#L71-L81)

```python
    def options(self, args):
        # 这里的父类就是 ComputeCase，已含 DiT 开关。
        opts = super().options(args)
        # BF16 组沿用原路径，不覆盖成 FP8 文件。
        if self.vae_format != "bf16":
            if self.vae_format == "triton-fp8":
                opts["model.vae.triton_fp8"] = True
            elif self.vae_format == "deepgemm-fp8":
                opts["model.vae.deepgemm_fp8"] = True
            else:
                raise ValueError(f"Unknown PixelUMM backend: {self.vae_format}")
            # 只有 FP8 组才传入 --vae-fp8 指向的文件。
            opts["model.vae.checkpoint"] = args.vae_fp8
        return opts
```

若只想恢复原来的计算方式，DiT 改为 `inference.dit_w8a8=none`，仍使用原 W8 权重。VAE 选择 BF16 对照时要同时换回 BF16 文件并关闭 FP8 后端。保留 FP8 文件而只关闭所有后端会触发格式检查。若要逐行核对相关提交，可在仓库根目录执行下列只读命令。

```bash
git show 2e6b677 -- configs/config.yaml hymm bench3.py benchint8.py
git show ae2a2fb -- configs/config.yaml hymm bench3.py benchint8vae.py benchseq.py
git diff 47f0f69 ae2a2fb -- quant_kernel_report.py report.py
```
