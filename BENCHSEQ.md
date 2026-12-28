# BenchSeq 长短输入对照

沿用 480×832、SegAR、SP8/TP1、整段解码和同一份 INT8 DiT 权重。新实验使用 Triton FP8 读取原有 PixelUMM FP8 单文件，文本、DiT 阶段卸载、DiT 解码卸载和 VAE 卸载全部关闭。历史用 recent，预算为 18 个 latent 帧对应的 Token 容量。实际保留量还受历史文本占用影响。

已有 DeepGEMM 目录时切换后端要新建输出目录，旧目录续跑仍使用旧后端。需要主动选择旧后端可加 `--fp8-backend deepgemm`。以下命令直接跑完 16 组并生成完整报告。

```bash
python wait8.py -- python benchseq.py --from-run output/vae --short /data/short.json --long /data/long.json --output output/seq_triton
python report.py output/seq_triton
```

完整 HTML 的“DiT 线性层”和“VAE 线性层”两张表列出两者的量化时间、矩阵乘法时间、合计和量化占比。按 Case 查看各卡调用次数、累计毫秒和单次平均微秒。快速报告跳过这些数据。列名和计时口径见 [逐卡报告](BENCHINT8VAE.md#逐卡报告)。

## 启动

在服务器仓库根目录执行。已有 BenchINT8VAE 目录时，可继承其中的权重路径、预设、seed 和去噪步数。两个输入各用一个独立的 JSON 文件，每个文件只跑第一条样本。也可以传推理入口支持的直接文本。命令中的路径均需替换为服务器实际路径。

```bash
python wait8.py -- python benchseq.py --from-run output/vae --short /data/short.json --long /data/long.json --output output/seq
```

从普通 BenchINT8 继承时，另外指定 FP8 解码器文件。若源目录没有 INT8 DiT 路径，可再加 `--int8 /data/dit_int8.safetensors`。

```bash
python wait8.py -- python benchseq.py --from-run output/int8 --vae-fp8 /data/pixelumm.safetensors-fp8 --short /data/short.json --long /data/long.json --output output/seq
```

默认依次采集 speed、modules、operators，16 组共 48 轮。仅测速可加 `--speed-only`，随后用下面的命令补齐其余轮次。若使用 `--case 1` 单独试跑，恢复时加 `--suite all` 扩展到全部 16 组。wait8 会重试失败轮次，持续 OOM 或 FP8 不兼容时用 Ctrl+C 暂停，查看对应目录的 run.log。

```bash
python wait8.py -- python benchseq.py --resume output/seq
python report.py output/seq --fast
python report.py output/seq
```

恢复时保持输入文件和配置不变。修改 prompt 或步数请新建输出目录。若旧实验设置了段数上限，注意核对 `inference.max_segments`。需要取消继承的上限时可在首次启动命令末尾追加 `-- inference.max_segments=null`。

## 编号和对照

| short | long | 注意力 | KV 存储 | DiT 计算 |
|---|---|---|---|---|
| 1 | 9 | Dense | BF16 | W8A16 |
| 2 | 10 | Dense | BF16 | W8A8 |
| 3 | 11 | Dense | INT8 | W8A16 |
| 4 | 12 | Dense | INT8 | W8A8 |
| 5 | 13 | Sparse | BF16 | W8A16 |
| 6 | 14 | Sparse | BF16 | W8A8 |
| 7 | 15 | Sparse | INT8 | W8A16 |
| 8 | 16 | Sparse | INT8 | W8A8 |

W8A16 对应 `none`，W8A8 对应 `all_linear`，对受支持的 INT8 线性层启用 Group128。稀疏组使用 Flex、Triton BF16 路由、compact 布局和 GPU 路由缓存，沿用预设的路由刷新、预热和保留比例。`sparse_optim` 始终关闭。稀疏卡数表示测速轮有稀疏调用的卡数，不代表每层每步都用了稀疏。

## 报告

### 480p 视频质量对照

在安装了 NumPy 和 OpenCV 的推理环境中运行。两个 baseline 参数分别传入 short、long 的本地参考视频文件路径。默认从各自成功的 speed 记录中选择生成 FPS 最高的组，平局取编号较小者。也可按 short、long 的顺序指定组号，下面的 8 和 16 仅作示例。

```bash
python seq_quality.py output/seq --short /data/short.mp4 --long /data/long.mp4
python seq_quality.py output/seq --short /data/short.mp4 --long /data/long.mp4 --cases 8 16 -o output/seq/report/quality_8_16.html
```

默认输出 `output/seq/report/quality.html`，可单独复制。每组读取 `speed/` 下唯一的 MP4（排除键盘叠加副本 `*_keys.mp4`）。脚本核对 480×832、播放帧率及帧数，按解码顺序配对。请使用相同提示词、种子、时间起点及编码设置的参考视频。全片 RGB PSNR、灰度 SSIM 和 RGB MAE 衡量与各自参考的差异，不能据此比较两个不同输入的绝对画质。逐帧滑块更新指标，三张预览图固定展示最低 PSNR 帧。

### 性能对照

先看 `output/seq/report/quick/index.html` 或同目录的 `sequence_gains.csv`。13 行中 Group128、INT8 KV、Sparse 各有 4 种固定背景，另有 1 行三项组合收益。每行左右并列 short 和 long 各自的加速比，数值大于 1 表示加速，显存差小于 0 表示节省。比如开启其他两项时，Group128 看 7→8 和 15→16，INT8 KV 看 6→8 和 14→16，Sparse 看 4→8 和 12→16。

每个输入内部检查实际 prompt 哈希、步数、种子、帧数、播放帧率、段长、块长、分辨率、Token 和逐卡审计。失败或数据不足的比较保留状态，加速比留空。详细的 26 对比较见 `comparisons.csv`，每组实测值见 `results.csv`。完整报告在 `report/index.html`，包含逐卡模块、算子、通信和 Trace 内核统计，详见 `report/kernels.csv`。

长文字可能只增加文本 Token。若想测试长视频的影响，建议用相同场景和相同开头、不同时间边界的 JSON，核对帧数、段数、视频 Token 总量和最大有效 Q。更多段可能只增加总工作量，单段最大 Q 不一定变大。两个不同 prompt 的 FPS 差异不能单独证明长度带来的影响。
