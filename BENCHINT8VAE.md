# BenchINT8VAE

固定 480×832、整段解码、SP8/TP1、INT8 DiT 权重、INT8 KV、文本卸载开启、DiT 两种卸载关闭、VAE 卸载开启。四组只切换 PixelUMM 精度与 DiT Group 128 算子。新实验默认使用 Triton FP8，失败不自动回退。可用 `--fp8-backend deepgemm` 选择旧后端。

| Case | VAE | DiT Group 128 |
|---|---|---|
| 1 | BF16 | 关，none |
| 2 | BF16 | 开，all_linear |
| 3 | Triton FP8 | 关，none |
| 4 | Triton FP8 | 开，all_linear |

用 1→2 和 3→4 看 DiT 算子的影响，用 1→3 和 2→4 看 VAE 量化的影响。none 仍使用 INT8 权重和 BF16 线性层计算。all_linear 启用 DiT 已量化线性层的 W8A8 计算。额外指定 --suite offload 时会再跑 VAE 卸载关闭的相同四组，编号 5–8。

## 运行

从已有目录继承输入、种子、BF16 解码器和 INT8 DiT 路径，另传同版本官方 PixelUMM FP8 单文件。下面两条启动命令任选一条。第一条从旧 VAE 实验读取已保存的路径。第二条从普通 INT8 实验启动，需要提供 FP8 权重文件。

```bash
python wait8.py -- python benchint8vae.py --from-run output/vae --output output/vae_triton
python wait8.py -- python benchint8vae.py --from-run output/int8 --output output/vae_triton --vae-fp8 /data/pixelumm.safetensors-fp8
```

默认一次启动四组，每组采集 speed、modules、operators。旧实验使用 `--resume` 会保留 DeepGEMM，切换后端请用新目录。`--suite deepgemm-check` 专门测试旧后端。只看 Triton 第三组可用 `--case 3`。

```bash
python wait8.py -- python benchint8vae.py --resume output/vae_triton
python report.py output/vae_triton
python report.py output/vae_triton --fast  # 跳过 Trace，不含内核耗时
```

## 逐卡报告

在 `report/index.html` 选择 Case 或直接打开 `report/cases/case-2.html`（2 替换为实验编号）。只下载总览文件也可以用下拉框切换，使用独立页面链接时需一起下载 `cases/`。快速报告在 `report/quick/`，包含相同的收益表和独立页面，省略 GPU Trace 内核统计。

首页总表按编号列出所有实验，高亮最高 FPS 和最低峰值显存。分辨率等共同条件写在表注中。下方按 DiT 计算、VAE 精度和 VAE 卸载分别对照，标题给出变化方向，表内保留另外两项条件。VAE 卸载关闭时仍执行解码。默认四组没有卸载开关对照，使用 `--suite offload` 可比较全部八组。

FPS 变化为（目标 FPS ÷ 基准 FPS − 1）× 100%。节省时间和峰值显存按基准减目标计算，正数表示节省，与 `comparisons.csv` 中的显存差符号相反。模块省时取自 modules 轮各自总耗时最长的 Rank，不能直接相加推算端到端省时。测速不可比时收益留空，模块缺失时仍保留可比的测速收益。原始倍率保留在 `comparisons.csv` 和量化对照的 `quant_gains.csv` 中。

原 BenchINT8 和新 BenchINT8VAE 均可导出。BenchINT8 的 `report/kernels.csv` 每个 Case 每卡一行，读取 operators 下的 `sample.rank*.chrome_trace.json.gz`。HTML 总览按 DiT、VAE、KV 与注意力分别给出每卡平均累计时间，卡数诊断保留在 CSV 中，详情给出各卡的调用次数、累计毫秒、单次平均微秒。Trace 缺失或损坏时耗时留空。有有效 GPU 记录但未匹配到名称时计数为零。未成功轮次的残留 Trace 仅供排查，比较性能时筛选 operators 为 ok 且 8 卡均有效的实验。

| Trace 名称 | 统计内容 |
|---|---|
| _quantize128、_gemm128 | DiT 激活量化与 INT8 矩阵乘法 |
| _vae_fp8_quantize、_vae_fp8_gemm | PixelUMM 激活量化与 Triton FP8 矩阵乘法 |
| _quantize_rows、_dequantize_rows | KV 写入量化和读取反量化 |
| flex_attention 或 flex_attn | 名称匹配的 Flex 内核，可能包含 DiT 和 VAE，编译改名可能漏计 |

quantize128_pct 是激活量化累计耗时除以它和 _gemm128 累计耗时之和，分母为 0 时留空。总览按有效卡的累计时间求比。GPU 内核会重叠，累计时间不能直接换算为推理延迟。切换 FP8 的速度和显存差异看 comparisons.csv 中的“PixelUMM BF16 → FP8”。

`results.csv` 的 `mean_dit128_total_ms` 和 `mean_vae_fp8_total_ms` 分别是两类线性层的每卡平均量化加 GEMM 时间，`vae_fp8_quantize_pct` 是 VAE 的量化占比。先核对 `trace_ranks`、`dit128_ranks` 和 `vae_fp8_ranks`。后两列统计同时命中对应量化和 GEMM 的卡数。窗口并行时部分卡可能未分到解码窗口。旧缓存升级后首次生成完整报告会重新解析 Trace。

Triton 实现参照 [vLLM v0.15.1 的分块浮点矩阵乘法](https://docs.vllm.ai/en/v0.15.1/api/vllm/model_executor/layers/quantization/utils/fp8_utils/)，仅适配本项目的 E4M3 权重与 FP32 缩放系数。权重每 128×128 元素共享一个系数，激活每行每 128 元素共享一个系数。仅替换 MLP 和 Q/O 五个投影，K/V 保持 BF16。需要能编译目标 GPU FP8 指令的 Triton，无需安装 vLLM 或升级 DeepGEMM。
