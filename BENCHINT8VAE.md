# BenchINT8VAE

固定 480×832、整段解码、SP8/TP1、INT8 DiT 权重、INT8 KV、文本卸载开启、DiT 两种卸载关闭、VAE 卸载开启。四组只切换 PixelUMM 精度与 DiT Group 128 算子。VAE 只使用项目原生 BF16 或 DeepGEMM FP8。FP8 失败不切换后端。

| Case | VAE | DiT Group 128 |
|---|---|---|
| 1 | BF16 | 关，none |
| 2 | BF16 | 开，all_linear |
| 3 | 原生 FP8 | 关，none |
| 4 | 原生 FP8 | 开，all_linear |

用 1→2 和 3→4 看 DiT 算子的影响，用 1→3 和 2→4 看 VAE 量化的影响。none 仍使用 INT8 权重和 BF16 线性层计算。all_linear 启用 DiT 已量化线性层的 W8A8 计算。额外指定 --suite offload 时会再跑 VAE 卸载关闭的相同四组，编号 5–8。

## 运行

从已有目录继承输入、种子、BF16 解码器和 INT8 DiT 路径，另传同版本官方 PixelUMM FP8 单文件。预量化文件绕过启动时的 SM90 转换检查，是否能执行 FP8 乘法取决于服务器的 DeepGEMM。先用第三组测速验证，失败时查看该组 speed/run.log。

```bash
python wait8.py -- python benchint8vae.py --from-run output/int8 --output output/vae --vae-fp8 /data/pixelumm.safetensors-fp8 --suite deepgemm-check --speed-only
```

成功后扩展至四组，复用已完成的测速。后续可直接 --resume output/vae。每组默认采集 speed、modules、operators。若已验证支持，可在首次命令中去掉 --suite deepgemm-check --speed-only 直接跑四组。

```bash
nohup python -u wait8.py -- python benchint8vae.py --resume output/vae --suite all > vae.log 2>&1 &
python report.py output/vae
python report.py output/vae --fast  # 只生成 report/quick/index.html 和汇总 CSV，跳过逐卡 Trace
```

## 逐卡报告

原 BenchINT8 和新 BenchINT8VAE 均可导出。BenchINT8 的 `report/kernels.csv` 每个 Case 每卡一行，读取 operators 下的 `sample.rank*.chrome_trace.json.gz`。HTML 总览给出有效卡数和每卡平均累计时间，详情给出各卡的调用次数、累计毫秒、单次平均微秒。Trace 缺失或损坏时耗时留空。有有效 GPU 记录但未匹配到名称时计数为零。未成功轮次的残留 Trace 仅供排查，比较性能时筛选 operators 为 ok 且 8 卡均有效的实验。

| Trace 名称 | 统计内容 |
|---|---|
| _quantize128、_gemm128 | DiT 激活量化与 INT8 矩阵乘法 |
| _quantize_rows、_dequantize_rows | KV 写入量化和读取反量化 |
| flex_attention 或 flex_attn | 名称匹配的 Flex 内核，可能包含 DiT 和 VAE，编译改名可能漏计 |

quantize128_pct 是激活量化累计耗时除以它和 _gemm128 累计耗时之和，分母为 0 时留空。总览按有效卡的累计时间求比。GPU 内核会重叠，累计时间不能直接换算为推理延迟。切换 FP8 的速度和显存差异看 comparisons.csv 中的“PixelUMM BF16 → FP8”。
