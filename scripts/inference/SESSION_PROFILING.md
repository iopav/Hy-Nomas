# 单卡会话与多卡离线 profiling

两套离线实验的目录、40 组配置编号、逐卡字段、算子和通信报告、排错与断点续跑命令见 [八卡 5090 离线实验结果阅读指南](BENCHMARK_OUTPUTS.md)。

## 5090 控制变量实验

在原容器和仓库根目录，指定已验证的 5090 配置。保留工作命令中的权重、Qwen、输入路径等公共 Hydra 参数，放在双连字符后。去掉手工设置的并行度、输出目录、种子、分辨率、稀疏、分块、profile 等由脚本控制的参数。输入使用普通离线 JSON 的第一条样本，预计算 Demo 相机和 skip_first_turn 不支持 chunk_ar。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python benchmark_5090.py --config configs/experiment/inference_5090.yaml \
    --chunk-size 5 --seed 42 -- \
    dit_weight="${Hy_Nomas_Model_Path}/DiT/distilled/diffusion_pytorch_model_ema_0_995.safetensors" \
    model.vae.checkpoint="${Hy_Nomas_Model_Path}/VAE/PixelUMM_FT/diffusion_pytorch_model.safetensors" \
    inference.prompt=/path/to/prompts.json
```

默认依次测试 720×1280、480×832，每个尺寸运行 seg_ar 稠密、seg_ar 稀疏和 chunk_ar 稠密。原版稀疏注意力要求 cache_txt=True，脚本跳过稀疏 chunk_ar，在汇总表中标记 UNSUPPORTED。默认 SP8、TP1，使用 Flex、完整历史、整段视频最终解码。稀疏组使用 Triton BF16 路由、compact 布局和节省显存模式。路由刷新步数、保留率和前置稠密层、步数继承实际配置。查看各目录 effective_config.yaml 和 command.json。正式样本每卡都要通过稀疏调用计数检查。

每组启动 speed、modules、operators 三个独立进程组，每次加载后同输入预热一次再测一次。默认共 18 次启动和 36 次推理。长输入会生成很大的逐卡 trace，优先用同一个短样本完成检查。可在双连字符前加 `--dry-run` 预览计划，`--passes speed` 只测 FPS，`--passes modules operators` 只采集分析结果，`--no-warmup` 测首次调用。每次使用新的输出目录，可用 `--output output/my_run` 指定。单组失败会留下 run.log 和错误，继续后续组合，最终返回非零退出码。

| 文件 | 统计口径 |
|---|---|
| output/grid_时间/fps.csv | 仅 speed，实际输出帧数除以最慢 rank 的样本秒数。realtime_ratio 为生成 FPS 除以播放 FPS。排除加载、预热、MP4 编码和写盘，不衡量直播首帧延迟 |
| summary.csv | 全部运行状态、实际输出尺寸、显存、输入签名、长度和失败原因。模块、算子运行的耗时含采集开销 |
| 每组各阶段的 segments.csv、chunks.csv | 分段和实际分块长度，以 latent 帧为单位。尾块过短会并入前块。视频 token 按实际空间网格统计，valid_text_tokens 扣除文本 padding。q_slots、kv_slots 是去噪时全局 Q/KV 序列长度，包含文本填充，未扣注意力掩码和稀疏筛选，不含 SP 通信填充。speed 还包含各 rank 的 CUDA event 区间，覆盖 AR 分块计算及缓存，不含整片 VAE 和文本编码 |
| modules/rank_timings.md、rank_stages.csv | 各卡分组和细分计时，使用下文相同口径。稀疏路径看 sparse_attention，不能仅看 flex_attention_call |
| operators/sample.rankN.* | 全样本 CPU、CUDA 算子自耗时前 100 和完整压缩 trace，包含 Qwen、DiT、VAE 和 CPU 输出交接 |
| operators/communication.csv | 按 rank 统计名称含 NCCL 的 GPU kernel 时间并集、与其它 kernel 的重叠、无其它 kernel 重叠的时间、c10d 主机调用次数。无匹配时留空。NCCL kernel 可能包含等待，独占时间不等于可消除的延迟 |
| operators/traffic.rankN.json | 仓库 SP 等分 all_to_all_single 的调用次数和本卡发给其它卡的逻辑字节，包含通信填充，排除本地分片。其他 collectives、协议开销和 PCIe 物理流量不在此计数中 |

## 多卡离线推理

在仓库根目录沿用跑通的 `inference_from_config.sh` 命令、模型和并行度。无需设置 SESSION_MODE。以下示例用 Bash 函数保留原命令的参数，将原来的 save_path 和 profile_memory 选项移除以避免重复。每次运行用新目录，避免跳过已有视频或混入旧结果。

```bash
profile_offline() {
    local out
    out=$(mktemp -d ./rank_profile_XXXXXXXX) || return 1
    echo "Output $out"
    (
        unset HY_PROFILE_DIR
        bash scripts/inference/inference_from_config.sh "$@" \
            inference.profile_memory=true inference.save_path="$out"
    ) && python -m scripts.inference.summarize_rank_timings "$out" --world-size 8
}

# 将原命令开头的 bash scripts/inference/inference_from_config.sh 替换为 profile_offline
# 已经有带 depth 和 wall_seconds 的 *.stages.rank*.jsonl 时可以直接运行
python -m scripts.inference.summarize_rank_timings ./outputs/your_run --world-size 8
```

`rank_timings.md` 按样本横向比较各 rank 的模块耗时和峰值显存。`rank_stages.csv` 保留每个 rank 的阶段名称、调用次数、包含子阶段的耗时、扣除子阶段的耗时和占比。日志按完成顺序写入，同名日志多次追加时只读取最后一次完整运行，末次不完整会报错。模型加载见 `model_load.rank*.json`。适用于单个模型并行组，每个样本都由全部 rank 处理。

计时覆盖推理到输出交给 CPU，排除视频编码、写盘和模型加载。阶段边界同步会计入等待并改变并行重叠，首次调用还可能包含编译。各卡之间存在并行，不能把它们的秒数相加。Flex 只统计已标记的 range attention 调用，未单独标记的通信仍留在所属阶段。旧日志包含的阶段取决于运行时版本。

单独看算子时，在另一个新输出目录用原离线命令运行，设 `inference.profile_memory=false`。在启动前执行以下命令。

```bash
export HY_PROFILE_DIR="$(mktemp -d "$PWD/rank_traces_XXXXXXXX")"
export HY_PROFILE_RANKS=0,1,2,3,4,5,6,7
export HY_PROFILE_SEGMENTS=0
export HY_PROFILE_SHAPES=0 HY_PROFILE_MEMORY=0 HY_PROFILE_STACK=0
```

窗口按 forward_with_cache 的缓存写入从 0 连续计数，直到下一个 DiT forward 前或 finalize 才关闭。窗口可能包含其间的解码和主机工作，不覆盖首次 DiT 之前的文本编码。每卡查看 segment00.rankN.cuda_self.txt、cpu_self.txt、chrome_trace.json.gz 和 windows.rankN.json。trace 结束后执行 `unset HY_PROFILE_DIR`。

## 单卡脚本会话

本入口直接调用原生 `CPTCausalInferencePipeline`，一个进程加载一次模型，然后逐轮提交结构化提示词。无需 Web、Gateway、PE 服务或 Diffusers 推理接口；项目本身的 Python/CUDA 依赖仍须安装。预设使用 INT8 DiT（BF16 计算）、BF16 PixelUMM、INT8 KV、滑动窗口、SP=TP=1，以及文本编码器、DiT、VAE 的 CPU offload。保留缓存的调用使用 `no_grad`，不使用仅适用于完整离线样本的 `inference_mode`。

## 启动

在 Linux GPU 服务器激活已安装仓库依赖的环境，从仓库根目录执行。VAE 必须使用非预量化 FP8 的权重；本入口关闭 CUTLASS/DeepGEMM FP8 路径，不依赖其 FP8 内核。实际 BF16 兼容性、显存与速度必须在目标 GPU 上验证，失败时不会自动切换精度或分辨率。

```bash
export SESSION_MODE=profile

bash scripts/inference/run_single_gpu_session.sh configs/experiment/single_gpu_session.yaml \
  dit_weight=/path/to/DiT/distilled_int8/diffusion_pytorch_model_ema_0_995_int8.safetensors \
  model.vae.checkpoint=/path/to/VAE/PixelUMM_FT/diffusion_pytorch_model.safetensors \
  model.text_encoder.model_name=/path/to/Qwen2.5-VL-7B-Instruct \
  inference.prompt=scripts/inference/examples/session_three_turns.json \
  inference.save_path=./outputs/session_profile_01
```

新命令默认使用 `off`，只运行一遍。用 `SESSION_MODE=timing` 记录模块耗时，`profile` 同时采集原生 trace，`timeline` 用于观察 GPU 调度。只有 `compare` 会依次运行 off、timing、profile 三遍。每次启动使用新的输出目录。使用默认 Qwen 模型时可省略文本编码器路径。脚本沿用 CUDA_VISIBLE_DEVICES，在可见设备中使用第一张卡。

启动脚本接受上面的会话预设，也可以省略预设路径。它复用官方单卡离线参数名，但本会话使用非 FP8 的 PixelUMM 权重。命令行路径优先于旧环境变量。旧版只通过 DIT_WEIGHT、VAE_WEIGHT 指定权重且不传预设时，仍默认运行 compare。

默认 trace 记录前三轮（编号从 1 开始）、算子形状及 PyTorch 内存事件；`--no-profile-memory` 关闭内存事件，`--profile-stack` 开启 Python 栈。未选中的 profile 轮次仍进行阶段计时。原有 `HY_PROFILE_*` DiT 窗口不会在此入口安装，不会与整轮 profiler 嵌套。原有离线入口的行为保持不变。

## 区分搬运、FlexAttention 和 GPU 等待

沿用上面的启动命令，分别设置 `export SESSION_MODE=timing` 和 `export SESSION_MODE=timeline`，两次使用相同输入和权重，分别指定不同的 `inference.save_path`。第二次可在命令末尾追加 `--profile-turns 2,3 --no-profile-memory`，只采集后两轮时间线。

先看 timing 的 report.md 和 report.json 中的 group_seconds。input_preparation 表示逐轮 JSON 整理，一次性文件读取在轮外。tokenization 单列分词，qwen 记录文本编码。model_and_kv_transfers 汇总显式标记的模型及缓存上下卡阶段，包含 CPU 调用和等待，不能代表纯 PCIe 传输。flex_attention_call 覆盖原生 range_attention 内的 compiled_flex 调用，包含可能的编译时间，不包括掩码准备，其他后端不会自动算入。dit_and_cache_except_flex 汇总其余已标记 DiT 和缓存工作。stage_seconds 保留原始细项。优先检查没有编译的后续轮，剩余项很大时不能直接判定模块瓶颈。

timeline 只加范围标记，不额外在每个模块边界同步，保留模型自身的同步和整轮同步。report.json 每轮 timeline 中的 activity_union_ms 分别统计本进程 kernel、GPU 拷贝、设备活动和 CPU 同步 API 的区间并集，各类别之间可重叠。matched_launches 表示按 correlation 匹配到的 kernel 数量，P50/P95 是从 CUDA 启动 API 返回到 kernel 开始的间隔，负值按零处理，单位微秒。未匹配时返回 null。长间隔可能来自本进程积压、流依赖或外部竞争，不能累计成整轮等待占比。需结合 trace 中的流和前序工作判断，外部竞争应另做独占 GPU 对照。此模式不输出同步阶段占比。

## 输入与会话边界

示例 `examples/session_three_turns.json` 包含一个人物、三轮连续动作，各五秒。顶层必须是仅含一个会话对象的列表；对象内 `subject_list` 描述主体，`segments` 给出逐轮动作。每段起止时间使用累计时间，必须从零开始且连续，段内动作时间也采用累计时间，入口复用原提示词处理将其归一化。每轮只处理该轮文本，未来动作不会提前送入 Qwen；本版只支持文本控制，不支持参考图、相机轨迹或终端临时输入。

每轮返回的视频只包含本轮帧，独立写入 MP4；模型的 KV 与位置状态跨轮保留。滑动窗口默认沿用低显存预设，因此保留的是受限历史，不是无限上下文。每轮报告包含缓存状态、帧计数、保留历史信息和实际生效配置。VAE 每轮独立解码，不声称具备 Demo 的跨轮重解码/稳定前缀流式播放效果。

## 耗时口径与输出

等待时间从本轮输入准备开始，至视频文件关闭且 CUDA 工作同步完成为止。模型加载、trace 启停与导出、报告生成、像素哈希另行处理，不计入用户等待；没有人为思考等待。首轮可能包含 JIT 编译，不与后续轮混成一个平均值。`timing` 和 `profile` 在阶段边界同步 CUDA，可能破坏执行重叠；`off` 不增加模块边界同步，但保留整轮同步与推理实现原有同步。

阶段包括 Qwen 文本编码、DiT 去噪、缓存写入、VAE 解码、模型 H2D/D2H 搬运、输出转换和视频编码写出。阶段报告保存 inclusive 与 exclusive 时间，占比使用 exclusive，避免将嵌套搬运重复计入父阶段。未覆盖操作和测量开销列为剩余项。VAE 内部等未单独标记的张量搬运仍可能包含在模块时间中，可以进一步从原生 trace 检查；不能宣称标记已分离所有 CUDA memcpy。

每个模式输出 `effective_config.yaml`、`input.json`、`report.json`、`report.md`、`turns.csv`、`stages.jsonl`、每轮 MP4；profile 另有 `turnNNN.chrome_trace.json.gz` 和 CPU/CUDA 算子表。trace 可用兼容 Chrome trace 的本地查看器打开。内存峰值是 PyTorch allocator allocated/reserved，不是全卡所有进程的显存峰值。算子 self CUDA 时间不等于用户墙钟等待，不用于直接加总轮次占比。

compare 根目录包含 `comparison.json` 和 `report.md`，对比等待时间与解码后 uint8 帧哈希。像素相等不代表潜变量逐位一致；像素不等也不自动说明 profiler 造成错误。新进程可能复用上一遍的磁盘编译缓存，报告记录编译活动及缓存环境，因此首轮差值不作为因果意义的 profiler 开销。先检查编译元数据，再比较后续无编译轮次。

## 验收与限制

运行 `python -m pytest tests/inference/test_single_gpu_session.py` 检查时间去重、输入隔离、失败保存和配置。真实 GPU 验收需要匹配权重与完整依赖：三轮视频均可解码、帧数符合请求，缓存段计数及位置递增，BF16 输出没有 NaN/Inf，trace 包含 Qwen/DiT/VAE/搬运/输出。异常会停止后续轮次并保留已有输出与报告；输出不自动回退。此入口没有在缺失权重的机器上声称通过完整模型验证。
