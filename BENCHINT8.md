# Hy-Nomas Group 128 W8A8

## 开关

现有 INT8 DiT checkpoint 保持不变。普通推理在原命令追加以下 Hydra 参数即可，切换模式后重新启动进程。未开启时走原有实现，无需加载新的 Triton 模块。

```bash
inference.dit_weight_quantization=int8 inference.torch_compile=false inference.dit_w8a8=img_mlp
```

| inference.dit_w8a8 | 计算范围 |
|---|---|
| none | 默认。已有 INT8 Linear 反量化后做 BF16 乘法 |
| img_mlp | 仅已有 INT8 的 img_mlp.fc1 和 img_mlp.fc2 |
| all_linear | 所有 Int8StoredBF16Linear。其他层、Attention 内积和 KV 存储不变 |

使用主推理 pipeline、TP=1、CUDA 和 Triton。编译版 pre/post 会绕过 Linear，启用 W8A8 时会拒绝该组合。日志中的 DiT W8A8 行给出选中的层数。模型已加载时可在两次推理间调用 configure_w8a8(transformer, "none") 关闭。开关不写入 state_dict，不会修改 checkpoint。

## 实验

集群实验沿用 bench3 的 Linux 启动脚本、SP8、TP1、预热、recent 历史窗口和采集逻辑。需要将已有实验目录和权重路径换为集群上的实际路径。

```bash
python benchint8.py --suite quick --dry-run
python benchint8.py --from-run /path/to/bench3 --int8 /path/to/dit_int8.safetensors --suite quick --speed-only --output output/int8_quick
python benchint8.py --resume output/int8_quick --suite all --profile
```

--from-run 提取 bench3 的输入与 seed，不复制旧计时。没有旧实验时可以直接指定预设、权重与输入。默认预设与 bench3 相同，若集群没有本地 inference_5090.yaml，可显式使用以下命令。

```bash
python benchint8.py --config configs/experiment/inference.yaml --int8 /path/to/dit_int8.safetensors --suite quick --speed-only -- model.vae.checkpoint=/path/to/pixelumm.safetensors model.text_encoder.model_name=/path/to/qwen inference.prompt=/path/to/prompt.json
```

quick 是 480×832、phase offload、整段解码、INT8 KV，按 none、img_mlp、all_linear 顺序运行。all 有 36 个 case，包含 480×832 和 720×1280、两种 KV 存储、phase 整段与流式解码、decode 整段解码。mlp 和 linear 分别只与基线对比一种 W8A8 范围。--case 使用完整列表从 1 开始的编号。默认每个 case 跑 speed、modules、operators 三次，--speed-only 仅测速度。恢复只测速时再次传 --speed-only。

可选卸载实验沿用原 phase 组的两种分辨率、流式开关、两种 KV 精度和三种计算范围。--suite dit-off 仅关闭 DiT 卸载（37–60），--suite all-off 关闭文本、DiT 和 VAE 卸载（61–84）。--suite offload 包含 24 组 phase 和上述 48 组。向已有目录补测可用 `python benchint8.py --resume output/int8_quick --suite offload --speed-only`，断点续跑时重复该命令。comparison.csv 仍在相同卸载配置内比较计算范围，跨卸载配置的比较查看 summary.csv。

summary.csv 和 fps.csv 记录原始指标。comparison.csv 只配对成功的 speed 结果，speedup 为同组基线秒数除以实验秒数，peak_delta_gib 为实验峰值减基线峰值。只运行单个 case 且没有对应基线时不产生对比行。核对 run.log 的层数、算子 trace 的 _quantize128 和 _gemm128，并检查同 seed 视频质量。速度对照不能代替生成质量评估。

## 离线报告

在仓库根目录执行 `python report.py output/int8`，将路径换成包含 benchint8.json 的实验目录。已有结果可以直接生成报告，无需重跑。打开 `report/index.html`，从下拉框选择 Case 查看逐卡数据、模块、算子和通信。仅测速的实验没有模块和算子明细。

使用 `python report.py output/int8 --fast` 可直接查看 `report/quick/index.html`，保留已有模块和算子汇总，跳过逐卡 Trace 解析。默认命令也会先生成快速报告，再打印每组每卡的解析进度。成功解析的结果保存在 `report/.trace-cache`，中断后重新运行可复用未变更文件的统计。

## 按报告编号下载和清理旧轮次

在服务器仓库根目录运行以下命令。把 `output/int8` 换成实验根目录，编号采用 report.py 的 Case ID，无需先生成 HTML。建议等选中的实验结束后再打包。

```bash
python find_cases.py output/int8 63 61
python find_cases.py output/int8 63 61 --pack
python find_cases.py output/int8 63 61 --videos
```

第一条打印绝对路径。第二条生成 `output/int8/cases_63_61.zip`，包含当前轮次的日志、视频和 Trace 等文件。第三条仅收集各轮 MP4 到 `output/int8/videos_63_61.zip`。两种打包都排除 previous 目录和符号链接，保留原文件，不覆盖同名 ZIP。为加快打包，ZIP 不压缩，需预留与文件总量相当的空间。

```bash
python clean_previous.py output/int8
python clean_previous.py output/int8 --delete
```

先预览，再按需执行第二条永久删除。清理覆盖该实验根目录下所有已识别的 Case，仅检查 speed、modules、operators 的时间戳归档。旧轮次状态会被重试覆盖，因此脚本根据 run.log 末尾的失败特征筛选，保留含 performance.json 或 segments.csv 的目录及无法判断的归档。删除时会重新扫描，建议暂停重试后操作。

`report/results.csv` 的 compute 列记录请求的计算范围。`report/comparisons.csv` 中筛选 comparison 以 W8A16 开头的行，查看 img_mlp 和 all_linear 相对同配置 none 的加速比和显存变化。失败或输入不匹配时保留状态并留空加速比。

## 实现和撤销

- configs/config.yaml 定义开关，hymm/pipeline/base.py 校验并选择层。
- hymm/models/dit/modules/int8_stored_bf16_linear.py 保留原路径并分派计算。
- hymm/models/dit/modules/int8_group_gemm.py 参考 [vLLM v0.15.1 分块算法](https://docs.vllm.ai/en/v0.15.1/api/vllm/model_executor/layers/quantization/utils/int8_utils/) 独立实现。每 token 每 128 个输入特征动态量化一次，权重每输出通道每 128 个输入特征一个 scale。INT32 局部点积按组缩放后 FP32 累加，加偏置后写 BF16。分组和输出 tile 独立，尾组掩码补零。
- bench3.py 提供共用调度入口，benchint8.py 定义矩阵和配对表。

本地源码回退补丁保存在 Git 忽略的 outputs 目录。运行以下命令前先保留后续自定义修改。检查失败时不要强行应用。反向应用会移除本次新增的文件和修改，保留其他工作区文件与实验结果。

```bash
git apply -R --check outputs/hynomas-w8a8.patch
git apply -R outputs/hynomas-w8a8.patch
```
