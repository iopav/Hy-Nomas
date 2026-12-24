# 八卡 5090 离线实验结果阅读指南

适用入口为 [benchmark_5090.py](../../benchmark_5090.py)、[bench2.py](../../bench2.py)、[bench3.py](../../bench3.py) 和 [wait8.py](../../wait8.py)。下文命令在服务器的仓库根目录用 Bash 执行。示例假设结果保存在 `output/b2`。已有实验只需要把这个路径换成实际目录。

## 5090 实验一离线报告

将下方路径替换为 `benchmark_5090.py` 输出的根目录，通常含 `summary.csv`、`fps.csv` 和各组子目录。脚本读取已有结果，无需重新推理。

```bash
python report.py output/grid_20261221_120000
```

在该目录的 `report/` 下打开 `index.html`。概览按尺寸筛选，选择 Case 后可查看 Segment、Chunk、Q/KV、逐卡耗时与通信，再选择 Rank 查看模块与算子 Top 10。可单独复制 HTML 到本地查看。`results.csv` 保存逐组汇总，`comparisons.csv` 保存四组同尺寸对照。

| 720p | 480p | 配置 | 对照目的 |
|---|---|---|---|
| 1 | 5 | SegAR Dense | 同尺寸基准 |
| 2 | 6 | SegAR Sparse | 比较稀疏注意力 |
| 3 | 7 | ChunkAR Dense | 比较分块生成 |
| 4 | 8 | ChunkAR Sparse | 原生不支持，记录为 UNSUPPORTED |

跨 AR 模式对比允许 Chunk 长度变化，仍要求实际尺寸、输入哈希、seed、步数、帧数、播放帧率和 Segment 长度一致。ChunkAR 未拆块时不算加速比。编号对应固定八个配置，缺少轮次显示“无记录”，可能只运行了部分 passes。卡数从 `command.json` 读取，缺失时提示按默认八卡展示。

## Bench3 量化实验速查

Bench3 固定 Dense SegAR、Flex、BF16 PixelUMM。统一启用 recent 滑动窗口，默认历史预算为 18 个 latent 帧。DiT 和 KV 的 INT8 均指存储精度，线性层与注意力使用 BF16 计算。不同组各自加载对应的权重，不在实验时转换 BF16 权重。

用 `--from-run` 新建 Bench3 实验时，省略 `--suite` 默认跑 full，共 44 组。原 28 组之后追加仅关闭 DiT 卸载和关闭全部模型卸载各 8 组。每组跑 speed、modules、operators，合计 132 轮。仅测速加 `--speed-only`，共 44 轮。显式指定 `--suite all` 或不带 `--from-run` 直接新建时仍为原 28 组、84 轮。单组用 `--case`。这里的 full 只表示实验范围，历史仍为 recent。

普通 `--resume` 保留目录原有范围。将旧 recent 目录扩展到 44 组可用 `python bench3.py --resume output/b3 --suite full`，之后直接续跑即可。Bench3 全量不包含独立脚本 benchint8.py 的 W8A8 计算实验。

可选的 INT8 DiT 卸载对照固定 SP8、TP1，覆盖两种分辨率、两种 KV 精度和流式开关。三行编号一一对应，补跑时加对应的 --suite，指定单组也需带上套件名。

| --suite | 文本 / DiT / VAE 卸载 | Case 编号 |
|---|---|---|
| offload 中的原基线 | 开 / phase / 开 | 2、4、6、8、18、20、22、24 |
| dit-off | 开 / 关 / 开 | 10、12、14、16、26、28、30、32 |
| all-off | 关 / 关 / 关 | 69–76 |

`--suite offload` 包含上表全部 24 组。旧 recent 目录补跑时，完整成功的轮次跳过，失败或缺失的轮次重试。中断后重复相同命令，保留 --suite。只测速可加 --speed-only。全关指关闭三个模型的卸载，不改变 KV 历史策略。建议先比较相同配置的 FPS、单卡峰值和失败记录，再判断能否常驻。

```bash
python bench3.py --resume output/b3 --suite all-off --case 70 --speed-only
nohup python -u wait8.py -- python bench3.py --resume output/b3 --suite offload > wait3off.log 2>&1 &
python report.py output/b3
```

| 720p | 480p | DiT 卸载 | 分段解码 |
|---|---|---|---|
| 1–4 | 17–20 | phase | 关 |
| 5–8 | 21–24 | phase | 开 |

每行四组按 DiT / KV 顺序固定为 BF16 / BF16、INT8 / BF16、BF16 / INT8、INT8 / INT8。只看权重量化可对比第 1 和 2 组。要验证 INT8 权重是否缓解 Streaming OOM，对比第 5 和 6 组。

### Bench3 并行实验

新增组沿用 Bench2 并行实验的整片解码和 DiT decode 卸载。仅测试 SP8 TP1 和 SP1 TP8，每组使用可见 GPU 列表的前八张卡。为兼容已有结果，保留原编号。旧两卡和四卡数据仍可查看，续跑不再调度这些组。TP 要求未量化 DiT 权重，KV 存储精度单独切换。每行按表中顺序编号。

| 720p | 480p | DiT / KV | 并行顺序 |
|---|---|---|---|
| 37、38 | 49、50 | BF16 / BF16 | SP8、TP8 |
| 43、44 | 55、56 | BF16 / INT8 | SP8、TP8 |
| 59 | 65 | INT8 / BF16 | SP8 |
| 62 | 68 | INT8 / INT8 | SP8 |

旧版 recent 全量目录可用 `--resume` 补齐当前 28 组。脚本恢复权重路径、输入、Seed、历史策略、Tile 和预热设置，逐轮跳过成功且文件完整的结果，重试失败或缺损的轮次。若已完成量化组的 48 轮，另有 36 轮并行实验。预览不改目录，正式全量续跑后报告覆盖新旧配置。不会启动 TP 搭配 INT8 DiT、TP 与 SP 同时大于 1 等不支持的组合。

```bash
python bench3.py --resume output/b3 --dry-run
nohup python -u wait8.py -- python bench3.py --resume output/b3 > wait3_resume.log 2>&1 &
python report.py output/b3
```

原来明确选了单组或套件的目录，默认沿用该范围。旧全量目录仅想重试 16 组量化配置时加 `--suite quant`，只跑新增组时加 `--suite parallel`。以 `--suite quant` 创建的 recent 目录可用 `--resume output/b3 --suite all` 扩展。仅测速用 `--speed-only`。需要单独目录时仍可用 `--from-run output/b3 --suite parallel --output output/b3p`，此时需手动指定原先的非默认帧预算、Tile 等设置。

仅跑八卡 BF16 DiT 对照用 `--suite tp`（8 组），只跑 INT8 DiT 的 SP8 decode 卸载组用 `--suite sp-int8`（4 组），量化矩阵用 `--suite quant`（1–8、17–24）。单组使用全局编号，如 `--case 38`。比较 37、38 看八卡 SP 与 TP，比较 37、59 看 SP8 下的权重量化。

在原容器仓库根目录执行。将 `output/b2` 和 `/data/w8.safetensors` 换成已有实验目录和兼容的 INT8 DiT 权重路径。也可以使用带 W8 清单的目录。BF16 路径取自原命令的 `dit_weight`，没有显式传过时补 `--bf16 /data/base.safetensors`。若原路径位于官方 `DiT/distilled/`，可以省略 `--int8`，脚本会尝试同级 `distilled_int8/diffusion_pytorch_model_ema_0_995_int8.safetensors`。预览不加载或校验权重，实际运行前会检查所需路径是否存在。

```bash
# 预览，不启动 GPU
python bench3.py --from-run output/b2 --int8 /data/w8.safetensors --dry-run
# 可选，先单独测第 2 组，输出使用独立目录
python bench3.py --from-run output/b2 --int8 /data/w8.safetensors --case 2 --speed-only --output output/check3
# 等待八卡后运行全部配置
nohup python -u wait8.py -- python bench3.py --from-run output/b2 --int8 /data/w8.safetensors --output output/b3 > wait3.log 2>&1 &
# 仅在原任务停止后续跑
nohup python -u wait8.py -- python bench3.py --resume output/b3 > wait3.log 2>&1 &
# 汇总，不重新推理
python report.py output/b3
```

新任务用 `--from-run` 复用输入，续跑用 `--resume` 读取 `bench3.json`。不要对 bench2 目录执行 bench3 续跑。等待脚本的数字简写仍指 bench2，bench3 请使用上面的完整命令。新 Prompt 可在首次启动命令末尾、日志重定向之前加 `-- inference.prompt=data/new.json`。

报告位于 `output/b3/report/`。打开 `index.html` 看量化总表、单组详情和各卡 Top 10。`results.csv` 的 `dit_precision`、`kv_precision` 表示请求的存储精度，`kv_int8_verified_ranks` 来自 speed 的逐卡 KV 审计，`max_gpu_kv_storage_gib` 是各卡 KV 存储快照的最大值。BF16 通常没有单独的 KV 审计文件，空值不能当零。单组详情中 DiT 存储包含 CPU 与 GPU 上的权重和缓冲区，不等于峰值显存。

`comparisons.csv` 比较权重、KV、Streaming、卸载、八卡 SP 与 TP。原 28 组对应 46 对，完整 44 组对应 86 对。若基准 OOM 而目标成功，报告保留双方状态并留空加速比。速度用 `generated_fps`，显存差用 `delta_gib`，负值表示目标组节省显存。

### Bench3 跨目录去重

在启动或续跑 Bench3 时，每个旧 Bench2 或 Bench3 结果根目录加一次 `--reuse`。目录中应有 `summary.csv`、`preset.yaml` 和实际的各轮文件。目标目录只放在 `--resume` 后，不要同时放在 `--reuse` 后。先预览，确认复用数量和待跑数量。

```bash
python bench3.py --resume output/b3 --reuse output/b2 --reuse output/old_b3 --dry-run
nohup python -u wait8.py -- python bench3.py --resume output/b3 --reuse output/b2 --reuse output/old_b3 > wait3_reuse.log 2>&1 &
python report.py output/b3
```

`Local` 是目标目录已完成的轮次，`reused` 是从其他目录命中的轮次，`pending` 是剩余待处理轮次。优先使用本地完整记录，再匹配 Bench3、Bench2，同类按参数顺序取首个匹配。speed、modules、operators 分开判断。失败或缺文件的来源不复用。只有组合、配置、命令、GPU 设置等匹配才复用，已有输入签名时还核对 Prompt 哈希等字段。标准 Bench2 关闭滑动窗口，与 recent 不匹配。手动改成相同 recent 配置的 Bench2 最多对应 1、5、17、21、37、38、49、50 共 8 组。

正式运行复制完整轮次到目标目录，不修改原目录。预留视频和 Trace 所需磁盘空间，使用已停止写入的来源目录。HTML 总表的“复用来源文件夹”显示旧实验目录名，部分复用或来自不同目录时附对应轮次。单组“旧结果来源”保留完整路径。`results.csv` 中的 `reuse_sources` 与总表一致，`summary.csv` 中为 `reused_from`。已复制的轮次后续不依赖源目录。未复制的轮次若要继续查找需再次提供 `--reuse`。旧记录不能证明同路径的外部权重、输入内容和软件环境没有变过，请仅选择可比的实验。`--from-run` 单独使用时只复用输入，不导入测量结果。

### Bench3 历史 KV 策略

所有新实验使用 `recent`，无需传 `--history`。文本和视频共享近期窗口的 Token 预算，默认 `--past-frames 18`，不限制当前段，不保留完整 CPU 归档。续跑保留原 recent 的帧预算。`report.py` 仍可查看旧策略及已停测的组。

旧目录若使用 full、uniform、recent_mix_uniform、temporal_context 或缺少历史策略记录，不能直接续跑。以下命令复用旧输入和权重路径，将 recent 实验写入新目录。新任务若需非默认 Tile 或帧预算，请手动指定。

```bash
nohup python -u wait8.py -- python bench3.py --from-run output/b3 --output output/b3r > wait3r.log 2>&1 &
python report.py output/b3r
```

## 1. 先看哪份结果

| 想回答的问题 | 先打开 | 接着核对 |
|---|---|---|
| 哪组最快，是否达到实时播放速度 | `fps.csv` | `status`、`actual_hw`、`frames`、`generated_fps`、`realtime_ratio` |
| 哪一轮失败，是否需要重跑 | `summary.csv` | 按 `folder` 找到该轮 `run.log` 的第一处异常 |
| 两组到底改了哪些开关 | 两轮的 `effective_config.yaml` | `command.json`、输入哈希、实际尺寸和各段长度 |
| 随着历史增长，后面的块是否变慢 | `speed/chunks.csv` | 同时看 `chunk_latents`、`kv_slots` 和各卡 `rankN_ar_ms` |
| 时间花在 Qwen、DiT、Attention 还是 VAE | `modules/rank_timings.md` | `modules/rank_stages.csv` 的调用次数和独占耗时 |
| 哪个算子慢，CPU 在等什么 | `operators/sample.rank0.cuda_self.txt` | 对照 CPU 表、慢卡和其他卡的 Trace |
| GPU 间通信是否和计算重叠 | `operators/communication.csv` | Trace 中的 NCCL Kernel 和其他 CUDA Stream |
| 为什么 OOM，卸载是否生效 | `run.log`、`*.stages.rankN.jsonl` | `*.offload.rankN.json`、`*.metrics.rankN.json`、其他进程的占用 |

先在总目录筛选结果。下面这段只使用 Python 标准库，按实际生成速度排序，同时列出失败、跳过及不支持的轮次。部分运行尚未产生汇总文件时，直接看当前轮次的 `run.log`。

```bash
R=output/b2
python - "$R" <<'PY'
import csv, sys
from pathlib import Path
root = Path(sys.argv[1])
with (root / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
for r in rows:
    if r["status"] != "ok":
        print(r["status"], r["case"], r["phase"], r.get("error") or r.get("reason"))
good = [r for r in rows if r["status"] == "ok" and r["phase"] == "speed"]
for r in sorted(good, key=lambda x: float(x["generated_fps"]), reverse=True):
    print("%6.2f FPS  %5.2fx  %5.2f GiB" % tuple(float(r[k]) for k in
          ("generated_fps", "realtime_ratio", "peak_allocated_gib")), r["case"])
PY
```

选一组往下看。以下为 bench2 第 1 组。查看第一套实验时，改用类似 `C="$R/720x1280_seg_ar_dense"` 的目录。

```bash
C="$R/720x1280_sp8_tp1_stream0_text1_dit-phase_vae1_tile0"
tail -30 "$C/speed/run.log"
head "$C/speed/chunks.csv"
cat "$C/modules/rank_timings.md"
head -25 "$C/operators/sample.rank0.cuda_self.txt"
head -25 "$C/operators/sample.rank0.cpu_self.txt"
cat "$C/operators/communication.csv"
```

## 2. 目录和实验编号

```text
output/grid_时间戳/ 或 output/bench2_时间戳/ 或 --output 指定目录
├── preset.yaml                 启动时复制的实验预设
├── bench2.json                 新版 bench2 的续跑参数
├── fps.csv                     仅 speed，每个配置一行
├── summary.csv                 每个配置、每个测量阶段各一行
└── 实验名/
    ├── speed/                  实际速度、长度、各卡分块时间
    ├── modules/                分模块计时和显存
    └── operators/              算子表、时间线、通信分析
```

[第一套实验](../../benchmark_5090.py)的目录按 `分辨率_AR类型_注意力类型` 命名。每个分辨率下，用 `seg_ar_dense` 对比 `seg_ar_sparse` 看稀疏效果，对比 `chunk_ar_dense` 看分块效果。原版 Sparse 要求 `cache_txt=True`，同一段的后续 Chunk 不满足该条件，`chunk_ar_sparse` 被标记为 `UNSUPPORTED`，空目录不表示 OOM。两种分辨率一共六组可运行配置。默认每组启动三轮。

[第二套实验](../../bench2.py)固定 Dense、SegAR、Flex，默认 40 组，每组依次执行 `speed`、`modules`、`operators`。全部成功时共 120 轮。`[i/n]` 是本次待执行的轮次进度，续跑时会重新计数。要指定配置，使用下表的 `--case` 编号。编号适用于默认 `--tile 0` 的完整矩阵。

| 720×1280 编号 | 480×832 编号 | Streaming | 文本卸载 | DiT 卸载 | VAE 卸载 | 并行与空间分块 |
|---:|---:|---|---|---|---|---|
| 1 | 19 | 关 | 开 | phase | 开 | SP8，tile 0，基准 |
| 2 | 20 | 开 | 开 | phase | 开 | SP8，tile 0 |
| 3 | 21 | 关 | 开 | phase | 关 | SP8 |
| 4 | 22 | 关 | 开 | decode | 开 | SP8，TP 对照 |
| 5 | 23 | 关 | 开 | decode | 关 | SP8 |
| 6 | 24 | 关 | 开 | off | 开 | SP8 |
| 7 | 25 | 关 | 开 | off | 关 | SP8 |
| 8 | 26 | 关 | 关 | phase | 开 | SP8 |
| 9 | 27 | 关 | 关 | phase | 关 | SP8 |
| 10 | 28 | 关 | 关 | decode | 开 | SP8 |
| 11 | 29 | 关 | 关 | decode | 关 | SP8 |
| 12 | 30 | 关 | 关 | off | 开 | SP8 |
| 13 | 31 | 关 | 关 | off | 关 | SP8 |
| 14 / 15 | 32 / 33 | 关 | 开 | decode | 开 | SP2 / TP2 |
| 16 / 17 | 34 / 35 | 关 | 开 | decode | 开 | SP4 / TP4 |
| 18 | 36 | 关 | 开 | decode | 开 | TP8 |
| 37 / 38 | 39 / 40 | 关 | 开 | phase | 开 | SP8，tile 512 / 256 |

读目录名 `720x1280_sp8_tp1_stream0_text1_dit-phase_vae1_tile0` 时，`stream0` 表示完整视频统一解码，`stream1` 表示分段流式解码。两种都会运行 VAE。`text1` 和 `vae1` 表示开启对应模型的 CPU 卸载。`dit-phase` 在去噪阶段把 DiT 放在 GPU 上，`dit-decode` 仅在整片解码时临时卸载，`dit-off` 表示关闭卸载，DiT 仍参与推理。

`tile0` 表示 PixelUMM 在每个时间窗口内处理完整空间范围。`tile512`、`tile256` 指空间块边长，默认重叠 64 像素。时间窗口、VAE 内部局部注意力和 DiT 稀疏路由分别由其他参数控制。`sp8_tp1` 使用八卡序列并行，`sp1_tp8` 使用八卡张量并行。当前模型要求 TP 大于 1 时 SP 为 1。两卡和四卡组使用可见设备列表的前两张或前四张。

**选择对照组**。720p 下比较 1 和 2 看 Streaming，1、4、6 看 DiT 卸载，1 和 8 看文本卸载，1 和 3 看 VAE 卸载，4 和 18 看同卡数 SP8 与 TP8，1、37、38 看空间分块。直接拿 1 和 18 比会同时改变并行方式和 DiT 卸载策略。480p 的对应编号见表。

## 3. 先确认输入与状态，再读 FPS

| 文件或列 | 如何解读 |
|---|---|
| `preset.yaml` | 原始预设副本，可能还引用其他 YAML。实际运行值见各轮 `effective_config.yaml` |
| `bench2.json` | 保存配置路径、公共覆盖项、seed、tile、重叠、预热和实验范围。续跑仍需原配置、输入文件及权重可访问 |
| `case`、`suite`、`phase`、`folder` | 配置名、所属实验组、测量轮次、输出位置。`suite` 可有多个值，表示共享基准，使用标准 CSV 解析器读取 |
| `status`、`error`、`reason` | `ok` 表示采集汇总成功，`failed` 表示启动、推理或采集失败，`skipped` 通常表示同组 speed 失败，`UNSUPPORTED` 表示第一套脚本主动排除 |
| `height/width`、`actual_hw` | bench2 的请求尺寸和实际输出尺寸。比较计算量时使用实际尺寸、`tokens_per_latent` 和帧数 |
| `prompt_sha256`、`seed`、`steps`、`frames` | 输入条目哈希、随机种子、推理步数配置、实际输出帧数。哈希不校验模型权重，也不保证逐像素一致 |
| `segments`、`chunks`、`segment_latents`、`chunk_latents` | 段数、块数、每段和每块的 latent 帧数列表。`max_q_slots` 和 `max_kv_slots` 是所有块中的最大逻辑序列长度 |
| `seconds`、`peak_allocated_gib` | 各 rank 中最长样本耗时和最大的 PyTorch 已分配显存峰值。两个最大值可以来自不同卡，不能把八卡时间相加 |
| `generated_fps`、`playback_fps` | 实际输出帧数除以测量秒数，以及配置的视频播放帧率 |
| `realtime_ratio`、`realtime` | 生成 FPS 除以播放 FPS，比值至少为 1 时标记 True。仅说明平均吞吐达标 |
| `first_frame_ar_s`、`blocking_decode_s` | bench2 流式组从日志取最后一次记录，分别为 AR 开始到首批画面可用的秒数、分段解码累计阻塞秒数。空值表示未记录，不能填零 |

默认每轮独立启动，先用同一条输入预热一次，再正式测一次。正式测量前各进程集合，样本边界同步 GPU。计时包含 Qwen、DiT、缓存、推理期间的数据搬运、通信、VAE 和输出交接到 CPU，排除模型加载、预热和 MP4 编码写盘。`modules` 的阶段同步和 `operators` 的追踪会引入额外开销，速度排名只用 `speed`。一次正式测量无法估计运行波动，接近的结果应使用新目录重复测量。

举例，生成 240 帧耗时 12.5 秒，则生成速度为 19.2 FPS。播放配置为 24 FPS 时实时倍率为 0.8。即使倍率超过 1，起播仍可能等待很久。流式首帧计时从 AR 开始，排除了前面的文本编码与播放器显示，离线 MP4 仍在最后统一写出。这些数字仅为举例。

## 4. 三轮都有的明细文件

`*` 代表实际视频名，`N` 是进程 rank。按 `command.json` 的 `CUDA_VISIBLE_DEVICES` 顺序映射到设备。例如列表为 `7,6,5,4,3,2,1,0` 时，rank 0 对应列表首项 7。以下文件按运行路径生成，某项功能关闭或提前失败时可能缺失。

| 文件 | 用途 |
|---|---|
| `command.json` | `argv` 记录启动脚本、SP/TP 和 Hydra 覆盖项。`env` 记录卡号、预热、测量轮次和部分 NCCL 设置 |
| `effective_config.yaml` | rank 0 在管线初始化后保存的合并配置。加载时 OOM 可能尚未生成，先查 `command.json` |
| `run.log` | 当前轮的标准输出和错误。可检索 OOM、首帧时间、分段解码、Chunk 各阶段耗时。预热与正式运行都可能打印日志 |
| `*.mp4`、`*.txt` | 生成视频，以及启用 Prompt 保存时对应的文本。部分配置会另存按键叠加视频。跳过首轮输出时可能有 `*.timeline.json` 记录裁剪位置和帧边界 |
| `*.performance.json` | 整个样本的原始指标。看 `ranks` 数组核对各卡，`chunks` 看实际块，`input_boundaries` 看输入边界。顶层 `timings` 取自写文件的 rank |
| `model_load.rankN.json` | 各卡加载模型的耗时和显存，独立于样本计时 |
| `*.metrics.rankN.json` | 本卡样本秒数、显存、模型存储字节、`sparse_calls`、`ar_chunk_ms` 等。`peak_reserved_gib` 包括分配器保留空间，`device_used_boundary_peak_gib` 在边界采样，可能包含其他进程，也可能漏掉短暂峰值 |
| `*.stages.rankN.jsonl` | 每行一个阶段记录。详细阶段见 modules，结束记录为 `sample_end`。检查 `depth`、`wall_seconds`、`peak_allocated_bytes`、`allocated_delta_bytes`，字节除以 2³⁰ 得 GiB。区分阶段内峰值与结束时净增长 |
| `*.attention.rankN.json` | Flex 路径的后端、掩码和调用统计。结合 `sparse_calls` 核对是否实际进入稀疏路径 |
| `*.kv.rankN.json` | 启用相应 KV 量化或滑窗优化才输出。默认 bench2 关闭这些选项 |
| `*.offload.rankN.json` | 启用卸载时查看 `policy`、参数与缓冲区所在设备、分片和搬运次数。部分策略提供 `transfer_seconds`。可能含预热累计值，不能再加到 speed 总时间上 |

比较同一分辨率两轮的合并配置时，输出路径本身会不同。bench2 还固定关闭 DiT 权重量化和 KV 量化，`--from-run` 只取指定的共同输入。跨脚本对比要检查这些差异。

```bash
D="$R/720x1280_sp8_tp1_stream1_text1_dit-phase_vae1_tile0"
diff -u "$C/speed/effective_config.yaml" "$D/speed/effective_config.yaml"
grep -iE 'out of memory|traceback|error|exception' "$C/speed/run.log" | head
grep -E 'First decoded frame|Blocking segment VAE decode' "$D/speed/run.log" | tail -2
```

### Segment、Chunk 和 Token

`segments.csv` 按段汇总，`segment` 为段编号，`latents` 为段长，`chunks` 为拆分数量，`video_tokens` 为各块视频 Token 总和。能把输入边界和实际帧数对应起来时才有 `input_frames`。`speed` 还按卡累加本段各块的 CUDA Event 时间。

`chunks.csv` 按实际处理顺序记录。先看 `segment`、`chunk`、`start_latent/end_latent` 和 `segment_start/segment_end`，了解块在段内的位置。第一套 ChunkAR 默认块长 5 个 latent 帧，尾块以实测 `chunk_latents` 为准。若每段只有一块，无法从这次运行判断进一步分块的影响。

| 字段 | 计算和限制 |
|---|---|
| `video_tokens` | `chunk_latents × tokens_per_latent`。`segment_latents` 表示所属段的总 latent 帧数 |
| `text_slots`、`valid_text_tokens` | 文本分配位置数和扣除填充后的有效文本数 |
| `q_slots`、`valid_q_tokens` | 视频 Token 加全部文本位置、视频 Token 加有效文本数 |
| `history_slots`、`kv_slots` | 历史缓存长度、历史加本块视频位置并在段首加入文本位置后的长度。这里是去噪时全局逻辑长度，未扣除稀疏筛选或掩码，也不含 SP 通信填充 |
| `rankN_ar_ms` | speed 轮每卡 CUDA Event 区间，单位毫秒。含去噪、缓存更新及区间内的等待。流式时还含分段解码，整片解码和前面的文本编码不在该区间 |

判断后段变慢是否与历史长度相关时，先选 `chunk_latents` 和 `tokens_per_latent` 相同的块，再观察 `kv_slots` 和逐卡时间。若块长、解码策略或文本长度也改变，单凭这张表不能将时间差归因给 KV。

## 5. 模块耗时与显存

先读 `modules/rank_timings.md` 的每卡总耗时、峰值和各模块最大值所在 rank，再到 `modules/rank_stages.csv` 查看未分组的阶段。模块计时在边界等待 GPU，包含同步与等待。某列出现 `—` 表示该卡缺少这个阶段。表中各行的最大值可能来自不同卡，不能相加。

| 列 | 使用方法 |
|---|---|
| `sample`、`rank`、`stage` | 样本、进程和阶段。常见项有 `qwen_text_encoding`、`denoise`、`cache_write`、`flex_attention_call`、`sparse_attention`、`vae_total`、`output_to_cpu` |
| `calls`、`inclusive_s` | 调用次数和包含已记录子阶段的累计秒数。用 `inclusive_s / calls` 区分单次变慢与调用增多，跳过次数为零的汇总行 |
| `exclusive_s`、`exclusive_pct` | 扣除已记录的嵌套子阶段后剩余的秒数，以及占本卡样本总时间的百分比。按模块画占比时使用这两列 |
| `rank_total_s`、`rank_peak_allocated_gib` | 这一卡的整轮时间和峰值，在各阶段行重复出现，不要跨行累加 |
| `unattributed_and_instrumentation` | 没有落入顶层计时范围的时间和测量开销，不能全部归给某个算子 |

例如去噪共 10 秒，唯一独立计时的子阶段 Attention 占 6 秒，则去噪的独占耗时为 4 秒。看 Sparse 时同时检查 `sparse_attention`，只看 `flex_attention_call` 会漏掉另一条路径。看 CPU Offload 时找 `_H2D` 和 `_D2H`。流式 `push_preview` 可能绕过 `vae_total`，应结合 `blocking_decode_s` 和时间线分析，不能把缺失项当作零秒。

## 6. 算子、通信和时间线

每卡都有 `operators/sample.rankN.cpu_self.txt` 与 `sample.rankN.cuda_self.txt`，按 CPU 或设备自身耗时列出前 100 项。先看耗时、调用次数，再看单次耗时。CPU 同步函数时间较长表示主机在等待，需看同期 GPU 是否忙碌。多个流可以并发，累计 Kernel 时间可能超过样本墙钟时间。

`operators/sample.rankN.chrome_trace.json.gz` 是该卡完整时间线。用支持 Chrome Trace 的查看器打开，必要时先用 `gzip -dc 文件名 > rank0.json` 解压。定位耗时最长的阶段，放大同时段的 CPU、CUDA Stream 和 NCCL 轨道，检查计算空隙、通信重叠与数据拷贝。先看模块表中最慢的 rank，再对照其他卡。不要把不同卡的本地时间戳直接当作已经对齐的全局时钟。

`operators/communication.csv` 每行对应一个 rank。统计范围是该轮整次样本，可能包含多个模型的通信。`operators/traffic.rankN.json` 提供其中 SP 计数的原始值。

| 列 | 含义 |
|---|---|
| `kernel_union_ms` | 所有已捕获 GPU Kernel 执行区间的并集，排除空闲间隙 |
| `nccl_kernel_count`、`nccl_union_ms` | 名称匹配 NCCL 的 Kernel 数量及时间并集，可能包含等待 |
| `overlap_other_kernels_ms` | NCCL 与其他 Kernel 同时运行的时间 |
| `nccl_only_ms` | NCCL 并集减去重叠时间。不能直接当成消除通信后可节省的时间 |
| `nccl_pct_kernel_busy` | NCCL 时间并集除以 Kernel 忙碌时间并集再乘 100。分母不含无 Kernel 的间隙 |
| `c10d_calls`、`nccl_kernel_sum_us` | 按名称统计的主机分布式调用次数、NCCL Kernel 累计微秒数。后者未去重，和毫秒并集口径不同 |
| `sp_all_to_all_calls`、`sp_all_to_all_send_bytes` | 已插桩 SP 等分 All-to-All 调用数、本卡发往其他卡的逻辑字节数。包含填充，排除本地分片。不能据此推算 TP 总流量或 PCIe 实际带宽 |

若计算从 0 到 6 毫秒、NCCL 从 4 到 10 毫秒，则忙碌时间为 10 毫秒，通信并集 6 毫秒，重叠 2 毫秒，只有通信运行 4 毫秒。TP 的 SP 字节列可能为零，仍需看 NCCL 时间线。多卡下若某卡未捕获 NCCL Kernel，汇总可能标记失败，先查 Trace、`communication.csv` 与采集环境。

## 7. 启动、续跑和失败排查

下列命令各自独立。`output/grid_01` 要换成已有第一套实验目录。`--from-run` 取输入并创建新任务，`--resume` 继续同一个 bench2 目录。新跑和续跑不能同时指向同一目录。

```bash
# 新跑全部 40 组，默认三轮。只测速可加 --speed-only
python bench2.py --from-run output/grid_01 --output output/b2
# 预览还缺哪些轮次，不启动推理
python bench2.py --resume output/b2 --dry-run
# 直接续跑
python bench2.py --resume output/b2
# 或等待八卡空闲后再续跑
nohup python -u wait8.py -- python bench2.py --resume output/b2 > wait.log 2>&1 &
tail -f wait.log
```

`wait.log` 记录监控状态和调度进度，每轮模型输出在对应的 `run.log`。wait8 默认每 10 秒轮询，首次启动、检测到占卡或某轮失败后，要求连续 60 秒八卡无计算进程、每卡显存使用不超过 512 MiB 且利用率不超过 5%。成功后下一轮前会立即复查，仍空闲就直接继续。它不预留 GPU，也不会中断正在执行的推理。

通过 wait8 启动 benchmark_5090、bench2、bench3、benchint8、benchint8vae 时，失败轮次排到队尾，成功轮次保留。speed 失败会暂缓该组剩余 profiling，modules 失败不阻塞 operators。每次重试前把失败目录归档到同级 .previous_ 时间戳目录。持续 OOM 或依赖错误也会反复重试并占用磁盘，请留意日志。参数错误、权重文件缺失等调度启动错误会直接退出。其他普通命令只能按整条命令重试。使用 `wait8.py --once -- ...` 可恢复原先仅启动一次的行为。

需要 Ctrl+C 停止时在前台运行，例如 `python -u wait8.py -- python benchint8vae.py --resume output/vae`。后台运行时对 tail -f 按 Ctrl+C 只停止查看日志。直接执行 benchmark 或用 --check 不会进入自动重试。

1. **续跑判定**。脚本校验预设副本、命令和记录的环境。仅当 `summary.csv` 对应行是 `ok` 且关键报告存在并非空时跳过。成功的 speed 可以直接复用，缺失的 modules 或 operators 会补跑。默认恢复三轮，即使上次只指定了 `--speed-only`。若仍只测速，续跑时也加该参数。
2. **旧目录**。没有 `bench2.json` 时，从旧版 bench2 的 `speed/command.json` 恢复共同输入。旧版未保存完整的实验范围，默认按全套补齐。只补一组可指定 `--case 19`，只补某类可指定 `--suite stream` 等。第一套 `grid_*` 目录不能作为 bench2 的续跑目录。
3. **中断或失败**。重试以一轮为单位，从该轮开头执行。旧目录保留为 `speed.previous_时间戳` 等。若 speed 失败，同组待运行的其他轮记为 `skipped`。若 modules 失败，operators 仍可独立成功。已成功的其他组不必重跑。若汇总文件丢失，脚本无法凭 MP4 判断成功，会再次执行。
4. **排查 OOM**。先找 `run.log` 中第一处异常和相关 rank，再看失败时正在加载、去噪、更新缓存还是解码。进程提前退出可能来不及写明细。对照同组成功轮次或相同输入的低分辨率组，并检查是否有其他任务占用显存。仅凭终止信号不能判定 OOM。
5. **参数变动**。续跑检查不覆盖外部权重、输入内容或所有依赖的完整性。替换权重、修改预设、切换可见卡列表或改变推理实现时，建议新建目录重新测量。不要手工把失败行改成 `ok`。每轮 Trace 和旧备份可能很大，续跑前检查磁盘余量。

## 8. 核对源码

- [两套实验共用的汇总和 NCCL 时间并集](../../benchmark_5090.py) 与 [bench2 实验矩阵和恢复逻辑](../../bench2.py)
- [推理入口、预热、跨卡汇总和保存](../../hymm/inference.py) 与 [Segment、Chunk 和缓存记录](../../hymm/pipeline/causal_ar.py)
- [阶段计时与显存采样](../../hymm/utils/inference_metrics.py)、[模块汇总](summarize_rank_timings.py) 和 [算子表与 Trace 导出](../../hymm/utils/session_metrics.py)
- [SP 通信字节计数](../../hymm/distributed/communications.py) 与 [单卡会话及第一套实验启动说明](SESSION_PROFILING.md)
