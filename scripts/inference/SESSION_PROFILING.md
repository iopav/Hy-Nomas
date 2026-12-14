# 单卡脚本会话与 profiling

本入口直接调用原生 `CPTCausalInferencePipeline`，一个进程加载一次模型，然后逐轮提交结构化提示词。无需 Web、Gateway、PE 服务或 Diffusers 推理接口；项目本身的 Python/CUDA 依赖仍须安装。预设使用 INT8 DiT（BF16 计算）、FP16 PixelUMM、INT8 KV、滑动窗口、SP=TP=1，以及文本编码器、DiT、VAE 的 CPU offload。保留缓存的调用使用 `no_grad`，不使用仅适用于完整离线样本的 `inference_mode`。

## 启动

在 Linux GPU 服务器激活已安装仓库依赖的环境，从仓库根目录执行。VAE 必须使用非预量化 FP8 的权重；本入口关闭 CUTLASS/DeepGEMM FP8 路径，不依赖其 FP8 内核。实际 FP16 兼容性、显存与速度必须在目标 GPU 上验证，失败时不会自动切换精度或分辨率。

```bash
export DIT_WEIGHT=/path/to/DiT/distilled_int8/diffusion_pytorch_model_ema_0_995_int8.safetensors
export VAE_WEIGHT=/path/to/VAE/PixelUMM_FT/diffusion_pytorch_model.safetensors
export SESSION_GPU=0
export SESSION_OUTPUT=outputs/session_trial_01
bash scripts/inference/run_single_gpu_session.sh
```

默认 `compare` 会依次启动三个新进程，分别运行 `off`、`timing`、`profile`，因此生成三遍完整会话。每遍的输出和计时独立。输出目录必须不存在，避免混入上次的结果。仅运行一遍或换输入可使用以下设置；其他 `key=value` 参数直接传入 Hydra，文本编码器本地路径也可以覆盖。

```bash
export SESSION_MODE=profile  # off / timing / profile / compare
export SESSION_INPUT=/path/to/session.json
export SESSION_OUTPUT=outputs/session_profile_01
bash scripts/inference/run_single_gpu_session.sh \
  --profile-turns 1,2,3 \
  model.text_encoder.model_name=/path/to/Qwen2.5-VL-7B-Instruct
```

默认 trace 记录前三轮（编号从 1 开始）、算子形状及 PyTorch 内存事件；`--no-profile-memory` 关闭内存事件，`--profile-stack` 开启 Python 栈。未选中的 profile 轮次仍进行阶段计时。原有 `HY_PROFILE_*` DiT 窗口不会在此入口安装，不会与整轮 profiler 嵌套。原有离线入口的行为保持不变。

## 区分搬运、FlexAttention 和 GPU 等待

先用下列两次独立运行定位瓶颈。两次使用相同输入和权重，分别选择尚不存在的目录。默认 compare 仍只跑 off、timing、profile 三遍。

```bash
SESSION_MODE=timing SESSION_OUTPUT=outputs/wait_01 bash scripts/inference/run_single_gpu_session.sh
SESSION_MODE=timeline SESSION_OUTPUT=outputs/trace_01 bash scripts/inference/run_single_gpu_session.sh --profile-turns 2,3 --no-profile-memory
```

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

运行 `python -m pytest tests/inference/test_single_gpu_session.py` 检查时间去重、输入隔离、失败保存和配置。真实 GPU 验收需要匹配权重与完整依赖：三轮视频均可解码、帧数符合请求，缓存段计数及位置递增，FP16 输出没有 NaN/Inf，trace 包含 Qwen/DiT/VAE/搬运/输出。异常会停止后续轮次并保留已有输出与报告；输出不自动回退。此入口没有在缺失权重的机器上声称通过完整模型验证。
