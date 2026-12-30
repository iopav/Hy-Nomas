# BenchSeq 双组时延与播放分析

从仓库根目录运行。输入 BenchSeq 结果目录和两个全局组号，下面的 4 和 16 仅为示例。默认只测指定的两组，保持 BenchSeq 的整片交付方式。加上 `--nsight` 后，每组依次参与测速、模块、算子、Nsight Systems 和 Nsight Compute 五轮，共启动十次，单机 SP8/TP1 串行执行。

```bash
python benchlatency.py --from-run output/seq_triton --cases 4 16 --output output/lat --wait8 --nsight
```

旧目录只需要 `benchseq.json`。脚本沿用其中的长短输入、权重路径、种子、FP8 后端和命令行覆盖项，按 BenchSeq 的全局组号选择长短序列、DiT 计算方式、KV 精度和稀疏开关。未指定的参数沿用服务器上配置路径指向的当前 YAML，可能与历史测速时不同。无需复制或覆盖旧 `preset.yaml`，也无需旧的测速日志、视频或性能文件。实际运行时需能访问配置、权重和输入文件。

加 `--dry-run` 可先查看两组参数和轮次，不启动 GPU。每组首次成功测速后，脚本在新输出目录写入 `case-组号.signature.json`，后续轮次按组核对 prompt 哈希、种子、步数、尺寸、帧数、播放帧率、边界和序列长度。更换输入或修改基础 YAML 后，请使用新输出目录，避免混用不同配置的结果。

| 参数 | 行为 |
|---|---|
| `--mode offline` | 默认只跑原组的整片交付。`stream` 只测按段交付，`both` 对每组各测两种交付方式，共四种配置 |
| `--repeat 3` | 每个配置独立启动三次 speed，沿用原先预热设置。模块、算子与 NCU 每种配置各跑一次。默认一次测速 |
| `--speed-only` | 跳过 modules 和 operators。显式指定的 Nsight 轮仍会运行 |
| `--budget 1` | 首批与每段回调的时间预算，单位秒。不会修改输入段长 |
| `--interval 0.25` | GPU 采样周期，单位秒。实际频率受 nvidia-smi 查询时间限制 |
| `--wait8` | 每轮开始前检查八张卡，要求连续空闲 60 秒。失败轮次留给 resume 重跑，永久 OOM 不会无限重试 |
| `--nsight` | 同时选择 NSYS 和 NCU，分别独立运行。默认两组共 10 轮，加 `--mode both` 后共 20 轮 |
| `--nsys` | 单独启用八卡时间线，要求容器内有 nsys。无 nsys 时其他轮继续运行 |
| `--ncu` | 另跑 Rank 0 硬件计数器采样，默认不开。需要容器内有 ncu，且 GPU 性能计数器访问已授权 |
| `--kernel _vae_fp8_gemm` | NCU 内核名称正则。默认覆盖 Group128、Triton VAE、部分 Flex、向量及 BF16 GEMM 内核。只针对本地计算内核，避免对 NCCL 重放 |
| `--launches 12` | NCU 在测量范围内筛选每个匹配名称的第一次调用，总启动次数上限默认 12，实际命中以 counters.csv 为准 |
| `--ncu-timeout 1800` | NCU 轮超时秒数。普通轮的 `--timeout` 默认 0，不设置上限 |

## Nsight 原生文件

两种原生报告都在对应 Case 子目录中。下载到本机后直接在相应软件中打开。HTML 内嵌图表，原生报告通过相对路径链接；单独下载 HTML 时需要另取原生文件。

| 示例路径 | 用途 |
|---|---|
| `case-4-offline/nsys/timeline.nsys-rep` | Nsight Systems 查看 8 个 Rank 的 CUDA、NVTX 和 OS Runtime 时间线。先定位 seq_rank_0 至 seq_rank_7，再看 denoise、cache_write、flex_attention_call、output_to_cpu 与 NCCL 内核 |
| `case-4-offline/ncu/kernels.ncu-rep` | Nsight Compute 打开 Rank 0 的内核采样。请求 Speed of Light、Roofline、内存、计算、占用、调度、Warp 停顿与指令相关面板。可用信息由设备和当前 NCU 版本决定 |
| `case-4-offline/ncu/counters.csv` | 原始 NCU Raw 表，带原始指标名及单位。对照 GUI 时按 Kernel Name、ID、Context、Stream、Grid 和 Block 定位 |
| `kernel_pressure.csv` | 汇总成功采样的每个内核，保留计算矩阵、向量、显存、缓存和分类依据，不按调用次数外推整次推理 |

`--nsight` 等价于 `--nsys --ncu`。若已有结果只需补采，执行 `python benchlatency.py --resume output/lat --nsight`。只装了 NCU 可换成 `--ncu`。原先只保存 CSV 的 NCU 轮需要重新采样，旧 CSV 无法还原二进制报告。失败时检查对应的 `run.log`、`status.json` 和 `counters.csv`。若出现 ERR_NVGPUCTRPERM，需要由服务器管理员授予性能计数器权限。

NSYS 只在正式样本触发 seq_capture，两端加入全卡同步以覆盖各卡。同步会出现在时间线的边界，不用它来计算首帧、卡顿或 RTF。NCU 可能重放内核或让其他卡等待，同样不参与这些时延计算。参考 [Nsight Systems 文档](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) 和 [Nsight Compute CLI 文档](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)。

## 断点与结果

```bash
python benchlatency.py --resume output/lat
python benchlatency.py --report output/lat
```

第一条恢复原计划、跳过已完成轮次，把需重试的旧目录改名为带 `.previous-` 的目录。第二条只重建报告，无需重新跑模型。至少一次测速通过后才继续该配置的分析轮。其他配置遇到失败仍会执行。每轮刷新 `index.html`，失败可查看 `status.csv` 和对应目录里的 `run.log`。只在手机上查看时下载独立的 `index.html` 即可。报告包含日志片段和实验配置，请按本地实验资料保管。

## 如何判断能否实时交互

1. **先看首批。** 从样本推理开始，到 Rank 0 首次完成稳定画面 uint8 转换。整片模式按原有输出接口等到完整视频回到 CPU。流式模式只交付稳定前缀，最终回调释放尾帧。首个预览另计第一个非空 CPU 回调，可以包含未来会被覆盖的帧。额外列出进程启动至首批时间，其中可能包含加载、预热及同步，不能当作纯模型冷启动延迟。
2. **再看播放缺口。** 第 i 批在 t_i 到达，此前交付 N_i 帧，播放帧率为 f。若希望整段不暂停，最早开播时刻为 max(t_i − N_i/f)，只考虑新增帧大于零的批次。减去首批时刻就是立即播放时的总卡顿时长。这里只模拟按时消费的理想播放器。到达图的横轴是推理墙钟，纵轴是已经交付的视频秒数。
3. **看 RTF。** 最慢进程的整次推理耗时除以（帧数 / 播放帧率）。RTF 小于 1 说明平均生成跟得上播放。首批等很久、后半段出帧过慢，仍然影响交互。报告同时检查首批、最慢段回调间隔、有效批次数与首批即播的卡顿。要求至少两次有效交付才能讨论持续生成。这个结论仅覆盖本次输入，不包含用户中途改指令到画面响应的延迟、网络、编码、播放器和排队。
4. **控制变量。** 同一个编号对比 offline 和 stream。输入长短、稀疏或量化开关不同的两个编号只能描述现象，不能把差异归因给某一项。平均速度和最慢段都应结合 tokens、历史槽位、实际视频时长和段数解读。建议多次测速，逐条查看 `summary.csv`，代表样本取总耗时最接近中位数的一次。
5. **定位瓶颈。** 先在 modules 找最慢阶段，再看 operators 的逐卡 Top 10 和 NCCL 未重叠时间。流式的 `vae_stream_preview` 含准备解码输入和 push_preview；整片的 vae_total 范围不同。各轮独立运行，不跨轮直接相减。测速轮秩 0 的稳定前缀转码会同步占用推理线程，属于被测交付成本。

## GPU 计算和访存

`speed-N/delivery.csv` 存每段交付轨迹，`gpu.csv` 是整次进程的设备采样，HTML 只展示模型测速区间。GPU 与显存活动率反映时间比例，不代表算力或 DRAM 带宽饱和度。[NVIDIA nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

`linear_model.csv` 按 Rank、模块、精度和 M/N/K 记录局部矩阵形状，M 为此次输入行数，K 为输入维度，N 为输出维度。用 2MNK 作为矩阵乘加操作量，用输入、权重、输出及量化相关显式读写估算逻辑字节数。强度是 op/B。这个模型没有统计完整网络 FLOPs 或实际 HBM/显存流量，未覆盖不通过模块 forward 的函数式算子，编译的 VAE 跳过形状挂钩。

### 如何读 Cube、Vec 与 Vec-bound

Cube 和 Vec 是这里方便分析的别名。它们没有覆盖所有 NVIDIA 执行单元。原始 CSV 以 NCU 指标名为准，优先读取 SM 的管线活动率，缺失时检查对应 SMSP 指标；汇总中的 `*_metric` 保留实际来源。

| 汇总字段 | 含义 |
|---|---|
| `cube_pct` | Tensor 管线活动率，百分比，不等于已达到理论峰值 FLOPS 的比例 |
| `vec_pct`、`vec_pipe` | 可用的 FMA、FP32、ALU 管线活动率最大值及来源。各管线可同时活动，不能相加 |
| `memory_pct`、`memory_pipe` | DRAM、L1/TEX、L2 吞吐相对各自持续峰值的百分比最大值及来源 |
| `read`、`write`、`gbps` | DRAM 实测读写字节数及读写合计 GB/s。内核时间 `ns` 为纳秒，`us` 为微秒 |
| `l1_hits`、`l2_hits`、`occ` | L1/L2 sector 命中率与活跃 Warp 占用率，单位 % |
| `*_instructions` | 对应管线执行指令条数，不等于浮点运算次数 |
| `cube_bound`、`vec_bound`、`memory_bound` | 1 表示此方向为候选，0 表示另一方向入选。三个字段都空表示无法归类 |

三类都可读且有 DRAM 计数时，最高达到 70% 并领先次高至少 15 个百分点才入选。差值记录在 `lead_pp`，这是经验筛选，并非硬件提供的瓶颈结论。比如 FMA 高时仍要回看 Warp State、调度和缓存吞吐。若缺失可在服务器运行 `ncu --query-metrics --query-metrics-mode all` 核对版本支持。参考 [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。

## 源码范围

- `benchlatency.py` 负责还原、调度、等待、设备采样和续跑。原有 BenchSeq 实验目录只读。
- `seq_latency_report.py` 负责播放分析、硬件计数器、模型估算、图表及 HTML。
- `hymm/inference.py` 与 `hymm/utils/seq_handoff.py` 在 HY_SEQ_LATENCY=1 时收集交付记录，modules 轮使用临时前向挂钩，NCU 轮由 HY_SEQ_NCU=1 打开 Rank 0 测量区间，nsys 轮加入全卡 NVTX 标记。仅支持未裁剪首轮的 SegAR 实验。
- `hymm/pipeline/causal_ar.py` 仅给上述实验的 modules、operators 和 nsys 轮增加流式解码计时。原有推理、量化内核及注意力算法不变。
