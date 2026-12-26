# PixelUMM Triton FP8 回退与恢复

`hynomas-vae-fp8.patch` 是基于 `47f0f69` 的正向补丁。仓库已包含这份实现，卸载时使用 `-R`。它同时回退 VAE 后端、配置、BenchINT8VAE 和 BenchSeq 的后端选择、报告的后端选择及相应实验文档，保留新版报告的统计和展示功能。原有 DiT INT8 Group128、KV 和稀疏实现均保留。

如果只想用原生 DeepGEMM 做对照，新建实验时加 `--fp8-backend deepgemm` 即可。回退代码不会解决旧版 DeepGEMM 在 SM120 上的 `Unknown recipe` 报错。

## 卸载

暂停实验，在仓库根目录检查 `git status --short`。如果有本地修改，先保存涉及补丁的文件。卸载后旧版报告和调度脚本无法识别 Triton 实验目录，建议先导出报告。

```bash
git apply -R --check patches/hynomas-vae-fp8.patch && git apply -R patches/hynomas-vae-fp8.patch
```

## 恢复

在已执行上述卸载的工作区运行以下命令。恢复后可以继续使用原 Triton 实验目录，也建议在下次拉取代码前恢复，避免本地修改与上游冲突。

```bash
git apply --check patches/hynomas-vae-fp8.patch && git apply patches/hynomas-vae-fp8.patch
```

以上命令只修改工作区文件，不改提交历史、模型权重、实验输出或 Python 环境。若检查失败，请核对当前版本和本地修改，不要强制应用。
