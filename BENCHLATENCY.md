# BenchSeq 双组时延与播放分析

## 已有实验先看这里

在原容器的仓库根目录执行一条命令即可续跑全部五轮。旧目录中的组号、输入、`--mode both`、测速重复次数和预热设置会恢复。之前已启用 NSYS 和 NCU 的目录也可直接用 `--resume output/lat`。下面以 `output/lat` 为例。

```bash
python benchlatency.py --resume output/lat --wait8 --nsight
```

例如 Case 2 的旧 NSYS 已成功且报告非空、推理命令和环境匹配，脚本会跳过它。Case 10 未完成的 NSYS 会先归档再补采，之后自动做 NCU。可选 `--dry-run` 仅预览已选配置和轮次。启动前脚本自动检查 Xid 监控和空闲状态，单独做只读检查可用 `python benchlatency.py --check`。若仍显示异常利用率，先让管理员检查设备。脚本不会重置 GPU、清空日志、提权或终止之前的任务。

只看现有数据可执行 `python benchlatency.py --report output/lat`。下载 `index.html` 可以离线看图表，原生 Nsight 文件需另行下载。报告包含实验配置和错误信息，请按本地实验资料保管。

## 新实验

```bash
python benchlatency.py --from-run output/seq_triton --cases 2 10 --mode both --output output/lat --wait8 --nsight
```

Case 2 和 10 都使用 Group128、BF16 KV 和 dense，分别使用 short 和 long 输入。旧目录只需 `benchseq.json`。按全局组号选择长短序列、DiT 计算、KV 和稀疏配置，沿用原输入、权重、种子、FP8 后端和命令行覆盖项，未指定项使用原路径指向的当前 YAML。无需旧的 `preset.yaml`、视频和性能文件。实际运行仍需访问配置、权重和输入。修改基础 YAML 或输入请另建输出目录。

每组首次成功测速后写入 `case-组号.signature.json`，后续八卡轮次按组核对 prompt 哈希、种子、步数、尺寸、帧数、播放帧率、边界和序列长度。基础计划包括 speed、modules、operators。加 `--nsight` 后自动按顺序测五轮，两个组号共十次。上面的 `--mode both` 测两种交付，共二十次。

| 参数 | 行为 |
|---|---|
| `--mode offline` | 默认整片交付。`stream` 只测按段交付，`both` 测两种。续跑恢复原值 |
| `--repeat 3` | 每个配置独立启动三次 speed。默认一次。模块轮仍只跑一次 |
| `--speed-only` | 只测速。之后可用 `--resume DIR --nsight` 补全其他轮次 |
| `--budget 1` | 首批与每段回调的时间预算，单位秒，不修改段长 |
| `--interval 0.25` | speed 轮的 GPU 采样周期，单位秒，实际频率受 nvidia-smi 耗时限制 |
| `--wait8` | 所有轮次均先检查八卡。指定后等连续空闲 60 秒，否则有忙卡立即退出。续跑继承原等待设置 |
| `--timeout 1800` | speed、modules 和 operators 每次启动的秒数上限。旧的无限等待设置不继承 |
| `--nsys-timeout 900`、`--ncu-timeout 600` | 两种工具的独立采集上限，单位秒。NCU 离线导出另限 120 秒。超时参数必须大于零 |
| `--nsight` | 包含 NSYS 和 NCU。也可以只追加 `--nsys` 或 `--ncu`。续跑时 `--skip-nsight` 仅本次跳过两者 |

## 五轮自动调度

所有配置先完成同一轮再进入下一轮。速度、模块、算子和时间线分别运行八卡推理，最后自动从模块记录提取形状做单卡 NCU。任一轮故障会停止，不会在 Xid 后自动重启。

| 轮次 | 范围、结果和限制 |
|---|---|
| operators | 八卡 torch.profiler，导出各卡 CUDA、CPU、通信和压缩 Chrome trace。仍会使用 CUDA 性能分析接口 |
| nsys | 打开 `case-10-offline/nsys/timeline.nsys-rep`，对照 seq_rank_0 至 seq_rank_7 的 CUDA 内核、通信与 NVTX 主机标记。只采正式样本，关闭 OSRT，保留完整长输入。不同采集设置的速度统一看 speed 轮 |
| ncu | 只向重放进程暴露第一张可见卡。无 torchrun、NCCL、模型加载或视频推理。采集 `ncu/kernels.ncu-rep` 后单独导出 `ncu/counters.csv`，汇总见 `kernel_pressure.csv` |
| 历史采集 | HTML 保留旧轮次和失败信息。本次完成度只统计本次计划。CSV 的 `scope` 用 `legacy_8gpu` 和 `single_gpu_synthetic` 区分新旧 NCU 数据 |

NCU 从已成功的 `modules/shapes.rank0.json` 读取 M/N/K 和调用次数，每个模块、每种精度挑选 M×N×K×调用次数最大的合适形状。用固定种子创建 BF16 合成输入和合成权重，省略偏置，预热一次后采样。支持 Group128 W8A8、W8A16 反量化加线性层、Triton VAE FP8 和普通 BF16 线性层。没有记录的形状、DeepGEMM FP8、过大的候选都会跳过。没有可用形状时停止，不会回退到八卡采集。

`ncu/replay.json` 记录选中的形状。实际命中以内核 CSV 为准，默认最多 12 个匹配启动，可用 `--kernel _vae_fp8_gemm --launches 2` 缩小采样范围。没有注意力、KV、通信、实际数据分布和整网负载，单卡计数器不能外推八卡速度或整体瓶颈。参考 [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) 和 [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)。

## 出错时看哪些文件

- NSYS 开始和结束时使用本机临时目录中的 CPU 信号。八卡完成当前 GPU 工作后，Rank 0 关闭采集，其他进程等关闭返回才进入后续指标通信。每个等待点上限 120 秒，整轮另有超时。只影响 NSYS 轮。旧实现退出最后一个 NCCL 同步后没有阻止其他进程提前进入下一次通信，存在时序风险，无法凭旧的 Xid 记录证明此次故障一定由它造成。
- `nsys/progress/rank*.jsonl` 记录每卡最后阶段。若停在 denoise、cache_write 或 vae_stream_preview，可对照调用次数定位。若 Rank 0 已到 closing 而其他卡在 drained，优先检查停止采集。所有卡 released 说明已完成关闭步骤。HTML 保留本轮及上次归档的可用线索。
- 根目录 `events.jsonl` 记录轮次检查和停止，`last_stop.json` 是最近一次失败的历史记录。每个轮次的 `events.jsonl` 保存 UTC 时间、PID、PGID、每 30 秒的进程快照及清理记录。另看 `launch.json`、`run.log` 和 `status.json`。等待空卡期间还没有本轮启动记录。
- 每次实跑优先使用 NVML 监听可见设备的新 Xid 事件，注册失败时尝试读取内核日志，只比较启动后的新记录。两个通道均不可用、监听失效、收到新 Xid、运行超时、子进程异常或结果校验失败都会停止。单独的 0x56 提示不等同于 Xid。可用 `--check` 检查容器权限。参考 [NVML 事件接口](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlEvents.html)。
- 等待空闲时，显存低于 100 MiB、没有计算 PID 且利用率连续 30 秒为 100% 会停止。进程正常退出后也会复查。这是异常筛查，不能诊断具体驱动缺陷。
- 请用 Ctrl+C 中断。Linux 下只处理本次独立启动器的后代，包含另建会话后被接管的孤儿进程。先发 TERM，等待最多 35 秒，再对剩余后代发 KILL 并复查 5 秒。外部强杀主脚本、宿主机故障、内核不可中断等待或驱动状态异常仍可能需要管理员介入。
- 排除故障后，重新执行对应命令。命令、环境与结果完整性校验通过的轮次会跳过，需重试的旧目录会改名为带 `.previous-` 的目录。首次续跑不重用旧的八卡 NCU 命令。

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
- `latency_guard.py` 负责健康检查、超时、进程跟踪和清理，`wait8.py` 对 BenchLatency 禁止外层自动重启。
- `latency_ncu.py` 只在单卡上重放独立线性算子，八卡推理不再开启 HY_SEQ_NCU。
- `hymm/inference.py` 与 `hymm/utils/seq_handoff.py` 在 HY_SEQ_LATENCY=1 时收集交付记录，modules 轮使用临时前向挂钩，nsys 轮加入 NVTX 标记。仅支持未裁剪首轮的 SegAR 实验。
- `hymm/pipeline/causal_ar.py` 仅给上述实验的 modules、operators 和 nsys 轮增加流式解码计时。原有推理、量化内核及注意力算法不变。
