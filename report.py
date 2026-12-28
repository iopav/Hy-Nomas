"""Summarize a benchmark_5090, bench2, bench3, benchint8 or benchint8vae run offline."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from html import escape
import json
import math
from pathlib import Path
import re
from statistics import mean

import bench2
from bench3 import QuantCase
from benchint8 import ComputeCase
from benchint8vae import VaeCase
from benchseq import SequenceCase
from quant_kernel_report import KERNELS, case_kernels

PHASES = ("speed", "modules", "operators")
SIGNATURE = ("actual_hw", "prompt_sha256", "seed", "steps", "frames", "playback_fps",
             "segment_latents", "chunk_latents")
GROUPS = {"qwen_text_encoding": "qwen", "text_encode": "qwen", "flex_attention_call": "flex",
          "denoise": "dit_cache", "cache_write": "dit_cache", "cache_attention": "dit_cache",
          "vae_total": "vae", "vae_decode": "vae", "postprocess": "vae",
          "unattributed_and_instrumentation": "unattributed"}
LABELS = {"qwen": "文本编码", "flex": "Flex", "dit_cache": "DiT 与缓存（扣除子阶段）",
          "vae": "VAE 与后处理", "transfer": "搬运", "unattributed": "未归因"}
IO_ERRORS = (OSError, ValueError, KeyError, TypeError, csv.Error)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f, strict=True)


def number(value):
    n = float(value)
    if not math.isfinite(n) or n < 0:
        raise ValueError(f"无效数值 {value!r}")
    return n


@dataclass(frozen=True)
class GridCase:
    height: int
    width: int
    rollout: str
    sparse: bool
    sp: int = 8
    tp: int = 1

    @property
    def label(self):
        return f"{self.height}x{self.width}_{self.rollout}_{'sparse' if self.sparse else 'dense'}"


def load_grid(root, rows, warnings, grid):
    # Experiment 1 has no run manifest. Its launcher uses one SP size for the entire grid.
    sizes = set()
    for c in grid:
        for phase in PHASES:
            command = root / c.label / phase / "command.json"
            if not command.is_file():
                continue
            try:
                argv = json.loads(command.read_text(encoding="utf-8"))["argv"]
                n = int(argv[argv.index("--sp-size") + 1])
                if n < 1:
                    raise ValueError()
                sizes.add(n)
            except (*IO_ERRORS, AttributeError, IndexError):
                warnings.append(f"{c.label}/{phase} 无法读取 SP 卡数")
    if len(sizes) > 1:
        raise ValueError("实验一目录中存在不同 SP 卡数，请按原始运行目录生成报告")
    if not sizes:
        warnings.append("缺少可读的 command.json，按实验一默认 SP8 展示。")
    cases = [replace(c, sp=next(iter(sizes), 8)) for c in grid]
    return cases, {c.label: i for i, c in enumerate(cases, 1)}, rows, warnings


def load_run(root):
    rows, warnings = {}, []
    manifest = next((root / name for name in ("benchseq.json", "benchint8vae.json", "benchint8.json", "bench3.json")
                     if (root / name).exists()), root / "bench2.json")
    settings = {}
    if manifest.exists():
        try:
            settings = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(settings, dict):
                raise ValueError("无效配置")
        except IO_ERRORS as e:
            settings = {}
            warnings.append(f"{manifest.name} 读取失败 {e}")
    for name in ("fps.csv", "summary.csv"):
        path = root / name
        if not path.exists():
            continue
        try:
            for r in read_csv(path):
                phase = r.get("phase") or ("speed" if name == "fps.csv" else "")
                if not r.get("case") or phase not in PHASES or not r.get("status") or None in r:
                    warnings.append(f"{name} 含不完整行")
                    continue
                rows[r["case"], phase] = r
        except IO_ERRORS as e:
            warnings.append(f"{name} 读取不完整 {e}")
    grid = [GridCase(h, w, rollout, sparse) for h, w in ((720, 1280), (480, 832))
            for rollout in ("seg_ar", "chunk_ar") for sparse in (False, True)]
    if not manifest.exists() and any((root / c.label).is_dir() or
                                     any((c.label, p) in rows for p in PHASES) for c in grid):
        return load_grid(root, rows, warnings, grid)
    tile = int(settings.get("tile", 0))
    observed = {k[0] for k in rows} | {p.name for p in root.glob("*_dit-*_tile*") if p.is_dir()}
    seq = manifest.name == "benchseq.json" or any("_seq-" in label for label in observed)
    vae = seq or manifest.name == "benchint8vae.json" or any("_pixelumm-" in label for label in observed)
    compute = vae or manifest.name == "benchint8.json" or any("_compute-" in label for label in observed)
    quant = compute or manifest.name == "bench3.json" or any("_w-" in label for label in observed)
    case_type = SequenceCase if seq else VaeCase if vae else ComputeCase if compute else QuantCase
    make_matrix = case_type.matrix if quant else bench2.matrix
    backend_options = {}
    if vae:
        inferred = "triton" if any("_pixelumm-triton-fp8_" in label for label in observed) else "deepgemm"
        backend_options["backend"] = settings.get("fp8_backend", inferred)
    all_cases = list(case_type.catalog(tile, **backend_options) if quant else make_matrix("all", tile))
    numbers = {c.label: i for i, c in enumerate(all_cases, 1)}
    cases = {}
    if settings:
        if settings.get("case") is not None:
            i = int(settings["case"])
            if not 1 <= i <= len(all_cases):
                raise ValueError(f"{manifest.name} 的编号超出范围")
            c = all_cases[i-1]
            cases[c.label] = c
        else:
            suite = settings.get("suite", "quant" if quant and not compute else "all")
            cases = {c.label: c for c in make_matrix(suite, tile, **backend_options)}
    else:
        warnings.append("无有效实验清单，仅列出已发现的配置，无法确定原计划范围。")
    for label in sorted(observed - cases.keys()):
        if quant:
            match = re.search(r"_tile(\d+)_w-", label)
            known = {c.label: c for c in case_type.catalog(int(match[1]), **backend_options)} if match else {}
            if label in known:
                cases[label] = known[label]
            else:
                warnings.append(f"忽略未知配置 {label}")
            continue
        m = re.fullmatch(r"(\d+)x(\d+)_sp(\d+)_tp(\d+)_stream([01])_text([01])_dit-(phase|decode|off)_vae([01])_tile(\d+)", label)
        if not m:
            warnings.append(f"忽略未知配置 {label}")
            continue
        h, w, sp, tp, stream, text, dit, vae, size = m.groups()
        cases[label] = bench2.Case(int(h), int(w), int(size), stream == "1", text == "1",
                                   dit, vae == "1", int(sp), int(tp))
    if not cases:
        raise ValueError("找不到有效实验配置，请指定 benchmark_5090、bench2、bench3、benchint8、benchint8vae 或 benchseq 的结果目录")
    if quant:
        for label, case in cases.items():
            saved = rows.get((label, "speed"), {})
            cases[label] = replace(case, history=settings.get("history") or saved.get("history") or "full",
                                   past_frames=settings.get("past_frames") or saved.get("past_frames") or None,
                                   gamma=settings.get("gamma") or saved.get("gamma") or None)
    return sorted(cases.values(), key=lambda c: numbers.get(c.label, 999)), numbers, rows, warnings


def diagnose(path, fallback):
    log = path / "run.log"
    try:
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 512 * 1024))
            tail = f.read().decode("utf-8", errors="replace")
    except OSError:
        tail = ""
    for category, pattern in [
        ("OOM", r"out of memory|OutOfMemoryError"),
        ("分配失败", r"CUBLAS_STATUS_ALLOC_FAILED"),
        ("配置", r"OverrideParseException|LexerNoViableAltException|ConfigCompositionException"),
        ("文件缺失", r"FileNotFoundError|No such file or directory"),
        ("磁盘", r"No space left on device|Disk quota exceeded"),
        ("采集", r"CUPTI|No NCCL kernels|no GPU kernels|Expected one performance file"),
        ("通信", r"NCCL error|DistBackendError|collective operation timeout"),
        ("进程终止", r"SIGKILL|exitcode\s*:\s*-9"),
        ("异常", r"\w+(?:Error|Exception):"),
    ]:
        match = re.search(r"^.*(?:" + pattern + r").*$", tail + "\n" + fallback, re.I | re.M)
        if match:
            return category, match[0].strip()[:280]
    return "未知", fallback[:280] or "未找到明确错误"


def modules(path, world):
    stages, totals = defaultdict(Counter), {}
    for row in read_csv(path / "rank_stages.csv"):
        rank, name = int(row["rank"]), row["stage"]
        if not name:
            raise ValueError("模块表缺少阶段名")
        totals[rank] = number(row["rank_total_s"])
        group = "transfer" if name.lower().endswith(("_h2d", "_d2h")) else GROUPS.get(name, name)
        stages[rank][group] += number(row["exclusive_s"])
    if set(totals) != set(range(world)) or min(totals.values()) <= 0:
        raise ValueError("模块表缺卡或时间无效")
    rank = max(totals, key=totals.get)
    costs = stages[rank]
    result = dict(module_rank=rank, module_total_s=totals[rank])
    for key in LABELS:
        if key in costs:
            result[key + "_s"] = costs[key]
    top = max(costs, key=costs.get)
    result.update(top_stage=LABELS.get(top, top), top_pct=100 * costs[top] / totals[rank])
    return result


def communication(path, world):
    data = list(read_csv(path / "communication.csv"))
    if len(data) != world or {int(r["rank"]) for r in data} != set(range(world)):
        raise ValueError("通信表缺卡或有重复 rank")
    if world > 1 and any(int(r["nccl_kernel_count"]) <= 0 for r in data):
        raise ValueError("部分卡没有 NCCL 记录")
    largest = max(data, key=lambda r: number(r["nccl_only_ms"]))
    result = dict(nccl_rank=int(largest["rank"]), nccl_only_max_ms=number(largest["nccl_only_ms"]))
    for key in ("nccl_union_ms", "nccl_only_ms", "overlap_other_kernels_ms", "nccl_pct_kernel_busy"):
        result["avg_" + key] = mean(number(r[key]) for r in data)
    if all(r.get("sp_all_to_all_send_bytes") for r in data):
        result["avg_sp_send_gib"] = mean(number(r["sp_all_to_all_send_bytes"]) for r in data) / 2**30
    return result


def speed(row):
    out = {k: row.get(k) or "" for k in (*SIGNATURE, "segments", "chunks", "tokens_per_latent",
                                          "max_q_slots", "max_kv_slots", "overlap")}
    for k in ("generated_fps", "seconds", "playback_fps", "peak_allocated_gib",
              "first_frame_ar_s", "blocking_decode_s"):
        if row.get(k):
            out[k] = number(row[k])
    if out.get("generated_fps", 0) <= 0 or not out["playback_fps"] or out.get("seconds", 0) <= 0:
        raise ValueError("缺少有效的速度、播放帧率或秒数")
    out["realtime_ratio"] = out["generated_fps"] / out["playback_fps"]
    return out


def summarize(root, case, num, records):
    out = dict(id=num, resolution=f"{case.height}x{case.width}", **asdict(case), case=case.label)
    world = case.sp * case.tp
    notes = []
    for phase in PHASES:
        path = root / case.label / phase
        row = records.get((case.label, phase), {})
        if row.get("reused_from"):
            out[phase + "_reused_from"] = row["reused_from"]
        status = row.get("status") or ("未完成" if path.exists() else "无记录")
        if row.get("warning") and row["warning"] not in notes:
            notes.append(row["warning"])
        if status == "UNSUPPORTED":
            out[phase] = status
            if row.get("reason") and row["reason"] not in notes:
                notes.append(row["reason"])
            continue
        error = row.get("error") or row.get("reason") or ""
        if status == "ok":
            try:
                if phase == "speed":
                    out.update(speed(row))
                    if "peak_allocated_gib" not in out:
                        notes.append("speed 缺显存峰值")
                elif phase == "modules":
                    out.update(modules(path, world))
                else:
                    out.update(communication(path, world))
                if not bench2.complete(path, phase, world):
                    notes.append(f"{phase} 部分原始文件缺失")
            except IO_ERRORS as e:
                status = "缺损"
                notes.append(f"{phase} {getattr(e, 'filename', None) or e}")
        elif status in ("failed", "未完成"):
            kind, message = diagnose(path, error)
            if status == "failed":
                status = kind if kind != "未知" else "failed"
            notes.append(f"{phase} {message}")
        elif error:
            notes.append(f"{phase} {error[:280]}")
        out[phase] = status
    if case.tp > 1:
        out.pop("avg_sp_send_gib", None)
    if isinstance(case, QuantCase) and out["speed"] == "ok" and (case.kv_precision == "int8" or case.history != "full"):
        audits = [read_metrics(root / case.label / "speed", f"*.kv.rank{i}.json") for i in range(world)]
        if case.kv_precision == "int8":
            count = sum(bool(a.get("int8_kv") and a.get("kv_storage_format") == "int8") for a in audits)
            out["kv_int8_verified_ranks"] = count
            if count != world:
                notes.append(f"INT8 KV 审计仅确认 {count}/{world} 卡")
        if all(audits):
            try:
                out["max_gpu_kv_storage_gib"] = max(number(a["gpu_kv_storage_bytes"]) for a in audits) / 2**30
            except IO_ERRORS:
                notes.append("KV 存储字节缺失")
        if case.history != "full":
            verified = [a for a in audits if a.get("history_sampling") == case.history]
            out["history_verified_ranks"] = len(verified)
            if len(verified) != world:
                notes.append(f"历史策略审计仅确认 {len(verified)}/{world} 卡")
            elif case.history != "recent":
                try:
                    out["cpu_archive_gib_sum"] = sum(number(a["cpu_archive_bytes"]) for a in audits) / 2**30
                    out["history_total_frames"] = audits[0]["history_total_frames"]
                    out["history_frame_ids"] = json.dumps(audits[0]["history_frame_ids"])
                    if any(a.get("history_frame_ids") != audits[0]["history_frame_ids"] for a in audits):
                        notes.append("各卡采样帧不一致，汇总仅显示 Rank 0")
                except IO_ERRORS:
                    notes.append("CPU 归档或采样帧记录不完整")
    if isinstance(case, SequenceCase) and out["speed"] == "ok":
        expected = "int8" if case.kv_precision == "int8" else "none"
        out["storage_verified_ranks"] = sum(a.get("kv_storage_format") == expected for a in audits)
        if out["storage_verified_ranks"] != world:
            notes.append("KV 存储格式与配置不符或缺少审计")
        metrics = read_metrics(root / case.label / "speed", "*.performance.json")
        try:
            if len(metrics["ranks"]) != world or {r["rank"] for r in metrics["ranks"]} != set(range(world)):
                raise ValueError("missing or duplicate ranks")
            chunks = metrics["chunks"]
            out.update(text_tokens=sum(int(v["valid_text_tokens"]) for v in chunks),
                       video_tokens=sum(int(v["video_tokens"]) for v in chunks),
                       max_valid_q=max(int(v["valid_q_tokens"]) for v in chunks),
                       sparse_ranks=sum(int(r["sparse_calls"]) > 0 for r in metrics["ranks"]))
            if out["sparse_ranks"] != (world if case.sparse else 0):
                notes.append("稀疏调用卡数与配置不符")
        except IO_ERRORS:
            notes.append("缺少测速轮实际 Token 或稀疏调用数据")
    out["notes"] = " | ".join(notes)
    return out


def comparison_bases(c):
    if isinstance(c, SequenceCase):
        bases = []
        if c.compute != "none":
            bases.append(("Group128", replace(c, compute="none")))
        if c.kv_precision == "int8":
            bases.append(("INT8 KV", replace(c, kv_precision="bf16")))
        if c.sparse:
            bases.append(("Sparse", replace(c, sparse=False)))
        if len(bases) == 3:
            bases.append(("三项全开 vs 全关", replace(c, compute="none", kv_precision="bf16", sparse=False)))
        return bases
    if isinstance(c, GridCase):
        if c.rollout == "chunk_ar" and not c.sparse:
            return [("Dense · SegAR → ChunkAR", replace(c, rollout="seg_ar"))]
        if c.rollout == "seg_ar" and c.sparse:
            return [("SegAR · Dense → Sparse", replace(c, sparse=False))]
        return []
    candidates = []
    if isinstance(c, VaeCase) and c.vae_format != "bf16":
        candidates.append(("PixelUMM BF16 → FP8", replace(c, vae_format="bf16")))
    if isinstance(c, ComputeCase) and c.compute != "none":
        candidates.append((f"W8A16 → W8A8 ({c.compute})", replace(c, compute="none")))
    if isinstance(c, QuantCase):
        if c.dit_cpu == "off" and not c.text_cpu and not c.vae_cpu:
            candidates.append(("同时关闭文本与 VAE 卸载", replace(c, text_cpu=True, vae_cpu=True)))
            candidates.append(("DiT phase → 三项卸载全关", replace(c, dit_cpu="phase", text_cpu=True, vae_cpu=True)))
        if c.dit_cpu == "decode":
            if c.sp > 2:
                candidates.append((f"SP{c.sp//2} → SP{c.sp}", replace(c, sp=c.sp//2)))
            if c.tp > 2:
                candidates.append((f"TP{c.tp//2} → TP{c.tp}", replace(c, tp=c.tp//2)))
        if c.dit_precision == "int8":
            candidates.append(("DiT 权重 BF16 → INT8", replace(c, dit_precision="bf16")))
        if c.kv_precision == "int8":
            candidates.append(("KV 缓存 BF16 → INT8", replace(c, kv_precision="bf16")))
    if c.stream:
        candidates.append(("开启 Streaming", replace(c, stream=False)))
    if not c.text_cpu:
        candidates.append(("关闭文本卸载", replace(c, text_cpu=True)))
    if not c.vae_cpu:
        candidates.append(("关闭 VAE 卸载", replace(c, vae_cpu=True)))
    if c.dit_cpu != "phase" and c.tp == 1:
        candidates.append(("DiT phase → " + c.dit_cpu, replace(c, dit_cpu="phase")))
    if c.tp > 1:
        candidates.append((f"SP{c.tp} → TP{c.tp}", replace(c, sp=c.tp, tp=1)))
    if c.tile and not isinstance(c, QuantCase):
        candidates.append((f"Tile 0 → {c.tile}", replace(c, tile=0)))
    return candidates


def comparisons(cases, rows):
    """Compare only matching cases, retaining unavailable pairs in the table."""
    pairs = []
    for c in cases:
        for name, base in comparison_bases(c):
            if base not in rows:
                continue
            a, b = rows[base], rows[c]
            pair = dict(comparison=name, resolution=b["resolution"], baseline=a["id"], target=b["id"],
                        baseline_fps=a.get("generated_fps"), target_fps=b.get("generated_fps"),
                        baseline_case=base.label, target_case=c.label)
            if isinstance(c, QuantCase):
                if isinstance(c, ComputeCase):
                    pair.update(baseline_compute=base.compute, target_compute=c.compute,
                                baseline_vae=getattr(base, "vae_format", "bf16"), target_vae=getattr(c, "vae_format", "bf16"),
                                baseline_vae_cpu=base.vae_cpu, target_vae_cpu=c.vae_cpu)
                pair.update(history=c.history, past_frames=c.past_frames, gamma=c.gamma,
                            baseline_sp=base.sp, baseline_tp=base.tp, target_sp=c.sp, target_tp=c.tp,
                            baseline_dit=base.dit_precision, target_dit=c.dit_precision,
                            baseline_kv=base.kv_precision, target_kv=c.kv_precision,
                            baseline_stream=base.stream, target_stream=c.stream,
                            baseline_offload=base.dit_cpu, target_offload=c.dit_cpu)
            keys = (*SIGNATURE, "overlap")
            if isinstance(c, SequenceCase):
                pair.update(sequence=c.sequence, baseline_sparse=base.sparse, target_sparse=c.sparse)
                keys += ("text_tokens", "video_tokens", "max_valid_q")
            if isinstance(c, GridCase):
                keys = SIGNATURE
                if c.rollout != base.rollout:
                    keys = tuple(k for k in keys if k != "chunk_latents")
            if a["speed"] != "ok" or b["speed"] != "ok":
                pair["status"] = f'{a["speed"]} → {b["speed"]}'
            elif isinstance(c, SequenceCase) and any(
                    r.get("sparse_ranks") != (r["sp"] if r["sparse"] else 0)
                    or r.get("storage_verified_ranks") != r["sp"]
                    or r.get("history_verified_ranks") != r["sp"]
                    or (r["kv_precision"] == "int8" and r.get("kv_int8_verified_ranks") != r["sp"])
                    for r in (a, b)):
                pair["status"] = "稀疏、历史或 INT8 KV 审计不全"
            elif any(a.get(k) in (None, "") or a.get(k) != b.get(k) for k in keys):
                pair["status"] = "输入或尺寸不一致 / 信息不全"
            elif isinstance(c, GridCase) and c.rollout == "chunk_ar" and (
                    not b.get("chunks") or not b.get("segments") or b["chunks"] == b["segments"]):
                pair["status"] = "未实际拆块或缺少块数"
            else:
                ratio = b["generated_fps"] / a["generated_fps"]
                pair.update(status="ok", speedup=ratio, fps_change_pct=(ratio - 1) * 100)
                if all("peak_allocated_gib" in r for r in (a, b)):
                    pair["delta_gib"] = b["peak_allocated_gib"] - a["peak_allocated_gib"]
            if isinstance(c, QuantCase) and any(getattr(c, key, None) != getattr(base, key, None)
                                                for key in ("compute", "vae_format", "dit_precision", "kv_precision")):
                add_quant_gains(pair, a, b)
            pairs.append(pair)
    return pairs


def add_quant_gains(pair, a, b):
    """Keep speed and module measurements separate, including partial runs."""
    pair["module_status"] = "测速不可比"
    if pair["status"] != "ok":
        return
    pair["saved_s"] = a["seconds"] - b["seconds"]
    if "delta_gib" in pair:
        pair["saved_gib"] = -pair["delta_gib"]
    if a["modules"] != "ok" or b["modules"] != "ok":
        pair["module_status"] = f'{a["modules"]} → {b["modules"]}'
        return
    missing = []
    for key, label in (("dit_cache", "DiT"), ("vae", "VAE")):
        before, after = a.get(key + "_s"), b.get(key + "_s")
        if not before or not after:
            missing.append(label)
            continue
        pair["baseline_" + key + "_s"] = before
        pair["target_" + key + "_s"] = after
        pair[key + "_speedup"] = before / after
    pair["module_status"] = "缺少 " + "、".join(missing) + " 计时" if missing else "ok"


def quant_table(pairs):
    gains = [p for p in pairs if "module_status" in p]
    if not gains:
        return ""
    columns = [("resolution","尺寸")] + ([("sequence","输入")] if "sequence" in gains[0] else [])
    return table("量化收益对照",
                 "基准 → 目标。端到端加速比 = 目标 FPS ÷ 基准 FPS，模块加速比 = 基准秒数 ÷ 目标秒数。"
                 "大于 1 表示加速。节省时间和显存均按基准减目标，负值表示增加。"
                 "端到端数据来自 speed。模块取 modules 轮各自最慢进程的 DiT 与缓存、VAE 与后处理独占耗时，"
                 "反映模块整体变化，不能当作单个 GEMM 的加速比。缺测或不可比显示 —。",
                 gains, columns + [("comparison","变量"), ("baseline","基准编号"), ("target","目标编号"),
                 ("speedup","端到端 (×)"), ("dit_cache_speedup","DiT 与缓存 (×)"), ("vae_speedup","VAE 与后处理 (×)"),
                 ("saved_s","节省时间 (s)"), ("saved_gib","节省显存 (GiB)"), ("status","测速可比性"),
                 ("module_status","模块状态"), ("baseline_dit_cache_s","基准 DiT 与缓存 (s)"),
                 ("target_dit_cache_s","目标 DiT 与缓存 (s)"), ("baseline_vae_s","基准 VAE 与后处理 (s)"),
                 ("target_vae_s","目标 VAE 与后处理 (s)")])


def sequence_gains(pairs):
    grouped = {}
    for p in pairs:
        key = (p["comparison"], p["baseline_compute"], p["baseline_kv"], p["baseline_sparse"])
        row = grouped.setdefault(key, dict(comparison=key[0], compute=key[1], kv=key[2],
                                           attention="Sparse" if key[3] else "Dense",
                                           resolution=p["resolution"]))
        seq = p["sequence"]
        row[seq + "_ids"] = f'{p["baseline"]} → {p["target"]}'
        row[seq + "_status"] = p["status"]
        if p["status"] == "ok":
            row[seq + "_speedup"] = p["speedup"]
            row[seq + "_delta_gib"] = p.get("delta_gib")
    return list(grouped.values())



def display(value):
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.2f}"
    return escape(str(value))


def table(title, subtitle, rows, columns, *, peak_q=None, signed=(), best=None):
    head = "".join(f"<th>{label}</th>" for _, label in columns)
    body = []
    for row in rows:
        cells = []
        for field, _ in columns:
            value = row.get(field)
            style = ""
            if field in (*PHASES, "status"):
                style = "good" if value == "ok" else "warn"
            elif field == "realtime_ratio" and value is not None and value >= 1:
                style = "good"
            elif field == "notes":
                style = "note"
            elif field == "q_slots" and peak_q and value == str(peak_q):
                style = "peak"
            shown = display(value)
            if field in signed and value is not None:
                rounded = round(value, 2)
                style = "good" if rounded > 0 else "warn" if rounded < 0 else ""
                shown = f"{rounded:+.2f}" if rounded else "0.00"
                if field == "fps_change_pct":
                    shown += "%"
            elif best and value is not None and best.get(field) == value:
                style = "peak"
            cells.append(f'<td class="{style}">{shown}</td>')
        body.append(f'<tr data-res="{display(row.get("resolution"))}">' + "".join(cells) + "</tr>")
    return (f"<section><h2>{title}</h2><p>{subtitle}</p>" +
            (f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
             if body else "<p>没有符合条件的记录。</p>") + "</section>")


VAE_CONTEXT = [("tile", "Tile"), ("history", "历史策略"), ("past_frames", "历史帧预算"), ("gamma", "γ")]
VAE_AXES = [("dit_mode", "DiT 计算"), ("decoder", "VAE 精度"), ("offload", "VAE 卸载")]


def vae_views(rows):
    """Keep presentation labels separate from the CSV fields."""
    views = {}
    for r in rows:
        mode = "W8A16" if r["compute"] == "none" else "W8A8"
        decoder = {"triton-fp8": "Triton FP8", "deepgemm-fp8": "DeepGEMM FP8", "bf16": "BF16"}[r["vae_format"]]
        offload = "开" if r["vae_cpu"] else "关"
        context = f'{mode} · {decoder} · VAE 卸载{offload}'
        config = (f'{context} · 权重 {r["dit_precision"].upper()} / KV {r["kv_precision"].upper()}'
                  f' · SP{r["sp"]}/TP{r["tp"]} · 整段 · 文本卸载开 · DiT 卸载关')
        config += "".join(f" · {label} {r[k]}" for k, label in VAE_CONTEXT if r.get(k) is not None)
        views[r["case"]] = dict(r, dit_mode=mode, decoder=decoder,
                                offload=offload, config=config, reuse_sources=reuse_summary(r))
    return views


def vae_comparisons(views, pairs, axes):
    groups = {}
    for p in pairs:
        a, b = views[p["baseline_case"]], views[p["target_case"]]
        changed = [(k, label) for k, label in axes if a[k] != b[k]]
        title = " · ".join(f"{label}　{a[k]} → {b[k]}" for k, label in changed)
        item = dict(a, ids=f'#{a["id"]} → #{b["id"]}', status=p["status"],
                    fps_change_pct=p.get("fps_change_pct"))
        if p["status"] == "ok":
            item["fps_pair"] = f'{p["baseline_fps"]:.2f} → {p["target_fps"]:.2f}'
            item["saved_s"] = a["seconds"] - b["seconds"]
            if "delta_gib" in p:
                item["saved_gib"] = -p["delta_gib"]
            for field in ("dit_cache_s", "vae_s"):
                if all(r["modules"] == "ok" and r.get(field) for r in (a, b)):
                    item["saved_" + field] = a[field] - b[field]
        groups.setdefault((title, tuple(changed)), []).append(item)

    if not groups:
        return ""
    html = ('<p style="margin-top:18px">编号和 FPS 均按基准 → 目标排列。FPS 变化相对基准计算，节省量按基准减目标计算。'
            '绿色正值表示改善，橙色负值表示退步。模块耗时取自独立的 modules 轮，不能相加推算总耗时。— 表示缺失或不可比。</p>')
    for (title, changed), items in groups.items():
        cols = [("ids", "编号")] + [axis for axis in axes if axis not in changed]
        cols += [("fps_pair", "FPS"), ("fps_change_pct", "FPS 变化"), ("saved_s", "省时 s"),
                 ("saved_gib", "省显存 GiB")]
        for key, label in (("saved_dit_cache_s", "DiT 与缓存省时 s"), ("saved_vae_s", "VAE 与后处理省时 s")):
            if any(key in item for item in items):
                cols.append((key, label))
        if any(item["status"] != "ok" for item in items):
            cols.append(("status", "可比性"))
        html += table(escape(title), "", items, cols,
                      signed=("fps_change_pct", "saved_s", "saved_gib", "saved_dit_cache_s", "saved_vae_s"))
    return html


def vae_overview(views, pairs, kernels, axes):
    rows = list(views.values())
    r = rows[0]
    fixed = [r["resolution"].replace("x", "×"), f'SP{r["sp"]}/TP{r["tp"]}', "整段解码",
             f'DiT 权重 {r["dit_precision"].upper()}', f'KV {r["kv_precision"].upper()}',
             "文本卸载开", "DiT 卸载关"]
    for key, label in VAE_CONTEXT:
        if (key, label) not in axes and r.get(key) is not None:
            fixed.append(f"{label} {r[key]}")
    good = [item for item in rows if item["speed"] == "ok"]
    best = {k: fn((item[k] for item in good if k in item), default=None)
            for k, fn in (("generated_fps", max), ("peak_allocated_gib", min))}
    ids = [("id", "编号")] + axes
    cols = ids + [("generated_fps", "FPS"), ("seconds", "总耗时 s"), ("peak_allocated_gib", "峰值显存 GiB")]
    for key, label in (("dit_cache_s", "DiT 与缓存 s"), ("vae_s", "VAE 与后处理 s")):
        if any(key in item for item in rows):
            cols.append((key, label))
    if len(good) < len(rows):
        cols.append(("speed", "测速"))
    if any(item.get("actual_hw") and item["actual_hw"] != item["resolution"] for item in rows):
        cols.insert(1, ("actual_hw", "实测尺寸"))
    html = table("BenchINT8VAE · 实验总表", "共同条件　" + escape(" · ".join(fixed)) +
                 "<br>VAE 卸载指 CPU 卸载，关闭时仍执行解码。W8A8 覆盖所有支持的量化线性层。"
                 "高亮为最高 FPS 和最低峰值显存。模块耗时取自 modules 轮总耗时最长的卡。", rows, cols, best=best)
    html += vae_comparisons(views, pairs, axes)
    html += '<details><summary>测速明细、缓存审计与复用来源</summary>'
    html += table("补充指标", "首帧从 AR 开始计时。", rows, ids + [
        ("first_frame_ar_s", "首帧 s"), ("blocking_decode_s", "阻塞解码 s"), ("max_q_slots", "最大 Q"),
        ("max_kv_slots", "最大 KV"), ("history_verified_ranks", "历史确认卡数"),
        ("kv_int8_verified_ranks", "INT8 KV 确认卡数"), ("max_gpu_kv_storage_gib", "单卡最大 KV GiB"),
        ("cpu_archive_gib_sum", "CPU 归档 GiB"), ("reuse_sources", "复用来源")]) + "</details>"
    if kernels:
        html += '<details><summary>GPU 内核耗时与调用统计</summary>' + kernel_overview(rows, ids) + "</details>"
    return html


def detail_csv(path, required):
    try:
        data = list(read_csv(path))
        if not data or any(None in r or not all(r.get(k) for k in required) for r in data):
            raise ValueError("表格为空或字段不完整")
        return data, ""
    except IO_ERRORS as exc:
        return [], f"{path.name} 缺失或不可读" if isinstance(exc, OSError) else f"{path.name} 数据不完整"


def read_metrics(folder, suffix):
    path = next(folder.rglob(suffix), None)
    if path:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except IO_ERRORS:
            pass
    return {}


def duration_ms(text):
    match = re.fullmatch(r"([\d.]+)(ns|us|µs|μs|ms|s)", text)
    if not match:
        raise ValueError("unknown profiler unit")
    return number(match[1]) * {"ns": 1e-6, "us": .001, "µs": .001, "μs": .001,
                               "ms": 1, "s": 1000}[match[2]]


def operator_rows(raw, kind):
    # The profiler uses fixed-width columns, including names containing spaces.
    lines = raw.splitlines()
    device = kind.upper()
    for i, line in enumerate(lines):
        if "Self CPU" in line and "# of Calls" in line and i:
            spans = [m.span() for m in re.finditer(r"-{3,}", lines[i-1])]
            break
    else:
        return []
    # "CUDA time avg" can overrun its 12-character header and shift "# of Calls".
    # The data rows still follow the ruler and the call count is the last column.
    keys = [line[a:b].strip() for a, b in spans]
    if not keys or not line.rstrip().endswith("# of Calls"):
        return []
    keys[-1] = "# of Calls"
    rows = []
    for line in lines[i+2:]:
        if line.lstrip().startswith("---"):
            break
        fields = dict(zip(keys, (line[a:b].strip() for a, b in spans)))
        try:
            cost = duration_ms(fields["Self " + device])
            calls = int(fields["# of Calls"])
            if calls <= 0 or cost <= 0:
                continue
            rows.append(dict(name=fields["Name"], cost=cost, calls=calls,
                             pct=fields.get("Self " + device + " %"),
                             total=duration_ms(fields[device + " total"]), avg=cost * 1000 / calls))
        except (KeyError, ValueError):
            continue
    return rows


def top_table(title, data, columns, note):
    if not data:
        return f"<h3>{title}</h3><p>无可用记录</p>"
    ordered = sorted(data, key=lambda r: r["cost"], reverse=True)[:10]
    peak = ordered[0]["cost"]
    rows = []
    for pos, item in enumerate(ordered, 1):
        values = []
        for key, _ in columns:
            val = item.get(key)
            if isinstance(val, float):
                val = f"{val:.6f}".rstrip("0").rstrip(".")
            values.append(f"<td>{display(val)}</td>")
        width = 100 * item["cost"] / peak if peak else 0
        rows.append(f'<tr><td>{pos}</td><td class="bar" style="--bar:{width:.2f}%">'
                    + display(item["name"]) + "</td>" + "".join(values) + "</tr>")
    head = "".join(f"<th>{label}</th>" for _, label in columns)
    return (f'<h3>{title}</h3><p>{note}</p><div class="scroll"><table><thead><tr>'
            f'<th>#</th><th>名称</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def rank_top(folder, rank, stages, comm, metrics):
    modules = []
    for r in stages:
        if r["rank"] != str(rank) or r["stage"] == "unattributed_and_instrumentation":
            continue
        try:
            cost = number(r["exclusive_s"]) * 1000
            calls = int(r["calls"])
            if calls > 0:
                modules.append(dict(name=r["stage"], cost=cost, calls=calls, avg=cost * 1000 / calls,
                                    pct=number(r["exclusive_pct"]), total=number(r["inclusive_s"]) * 1000))
        except IO_ERRORS:
            continue
    fields = [("cost", "独占 ms"), ("pct", "独占 %"), ("calls", "次数"),
              ("avg", "单次独占 μs"), ("total", "包含子项 ms")]
    html = top_table("模块耗时 Top 10", modules, fields,
                     "按独占墙钟时间排序，包含同步等待。未归因时间不参与排名。")
    for kind in ("cuda", "cpu"):
        path = folder / "operators" / f"sample.rank{rank}.{kind}_self.txt"
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            raw = ""
        items = operator_rows(raw, kind)
        html += top_table(f"{kind.upper()} 算子 Top 10", items, fields,
                          "按 Profiler Self 耗时排序，单次独占由累计值除以调用次数计算。占比沿用原表，不能相加推算整轮时间。")
        if raw:
            html += (f"<details><summary>展开 {kind.upper()} 原始算子表（最多 100 项）</summary>"
                     f"<pre>{escape(raw)}</pre></details>")
    for field, label, scale, unit, desc in (
            ("nccl_kernel_sum_us", "NCCL Kernel", .001, "累计 ms", "同名 Kernel 累加，未扣除重叠。"),
            ("c10d_calls", "c10d 通信调用", 1, "次数", "按 CPU 侧调用次数排序。")):
        data = []
        try:
            counts = json.loads(comm.get(field) or "{}")
            if isinstance(counts, dict):
                data = [dict(name=k, cost=number(v) * scale) for k, v in counts.items()]
        except IO_ERRORS:
            pass
        html += top_table(label + " Top 10", data, [("cost", unit)], desc)
    peaks = []
    timings = metrics.get("timings")
    if isinstance(timings, dict):
        for name, stage in timings.items():
            try:
                peaks.append(dict(name=name, cost=number(stage["peak_allocated_bytes"]) / 2**30,
                                  reserved=number(stage["peak_reserved_bytes"]) / 2**30))
            except IO_ERRORS:
                continue
    html += top_table("阶段显存峰值 Top 10", peaks, [("cost","已分配 GiB"), ("reserved","已保留 GiB")],
                      "按模块运行时的本卡显存峰值排序，包含已经驻留的模型与缓存，不能视为模块新增显存。")
    return html


def rank_details(folder, row, world):
    if all(row[p] == "无记录" for p in PHASES):
        return ""
    stages, _ = detail_csv(folder / "modules/rank_stages.csv", ["rank", "stage"])
    comm, _ = detail_csv(folder / "operators/communication.csv", ["rank"])
    comm = {item["rank"]: item for item in comm}
    timings, offloads, panels, options = [], [], [], []
    default = row.get("module_rank", 0)
    for rank in range(world):
        speed = read_metrics(folder / "speed", f"*.metrics.rank{rank}.json")
        if "dit_precision" in row:
            kv = read_metrics(folder / "speed", f"*.kv.rank{rank}.json")
            speed["kv_format"] = kv.get("kv_storage_format")
            speed["sampling"] = kv.get("history_sampling")
            speed["selected_frames"] = kv.get("history_frame_ids") or None
            speed["history_frames"] = kv.get("history_total_frames")
            speed["updates"] = kv.get("history_updates")
            try:
                speed["archive_gib"] = number(kv["cpu_archive_bytes"]) / 2**30
            except IO_ERRORS:
                pass
            try:
                speed["dit_storage"] = sum(number(v) for v in speed["model_storage_bytes"]["dit"].values()) / 2**30
            except (KeyError, TypeError, ValueError, AttributeError):
                pass
            try:
                speed["kv_storage"] = number(kv["gpu_kv_storage_bytes"]) / 2**30
            except IO_ERRORS:
                pass
        metrics = read_metrics(folder / "modules", f"*.metrics.rank{rank}.json")
        load = read_metrics(folder / "speed", f"model_load.rank{rank}.json")
        offload = read_metrics(folder / "speed", f"*.offload.rank{rank}.json")
        timings.append(dict(speed, rank=rank, load_s=load.get("total_seconds"),
                            load_gib=load.get("peak_allocated_gib"), modules_s=metrics.get("total_seconds")))
        for model in ("text_encoder", "dit", "pixelumm"):
            stats = offload.get(model)
            if isinstance(stats, dict):
                offloads.append(dict(stats, model=model, rank=rank,
                                     h2d=stats.get("gpu_transfers", stats.get("gpu_restores")),
                                     calls=stats.get("completed_calls", stats.get("completed_phases"))))
        options.append(f'<option value="{rank}"{" selected" if rank == default else ""}>Rank {rank}</option>')
        panels.append(f'<div data-rank="{rank}"{"" if rank == default else " hidden"}>'
                      + f"<h3>Rank {rank}</h3>" + rank_top(folder, rank, stages, comm.get(str(rank), {}), metrics) + "</div>")
    html = ('<section class="ranking"><label>逐卡 Top 10　<select class="rank-select">'
            + "".join(options) + "</select></label>"
            "<p>默认选 modules 总时间最长的卡，缺失时选 Rank 0。条形长度相对本表第一名。"
            "模块、算子、通信来自不同测量口径，失败轮次的残留数据仅供排查。</p>"
            + "".join(panels) + "</section>")
    html += table("逐卡速度与显存", "加载和测速分别计时。设备占用仅在阶段边界采样，可能包含其他进程。",
                  timings, [("rank","Rank"), ("gpu","设备"), ("load_s","加载 s"), ("load_gib","加载峰值 GiB"),
                            ("total_seconds","测速 s"), ("peak_allocated_gib","已分配峰值 GiB"),
                            ("peak_reserved_gib","已保留峰值 GiB"), ("device_used_boundary_peak_gib","设备占用 GiB"),
                            ("modules_s","模块轮 s"), ("sparse_calls","稀疏调用")])
    if "dit_precision" in row:
        if row["history"] != "full":
            html += table("历史 KV 采样与归档", "展示生成结束前最后一次 KV 审计。帧 ID 是 latent 索引，recent 不保留完整归档。"
                          "CPU 归档仅统计缓存载荷，不代表主机总内存。",
                          timings, [("rank","Rank"), ("sampling","实际策略"), ("archive_gib","CPU 归档 GiB"),
                                    ("history_frames","累计帧数"), ("updates","更新次数"), ("selected_frames","选中帧 ID")])
        html += table("量化存储核对", "DiT 为本卡进程在 CPU 和 GPU 上的存储总和。KV 取自 speed 的逐卡审计，常规 BF16 可能没有审计文件。两项均非推理峰值。",
                      timings, [("rank","Rank"), ("dit_storage","DiT 存储 GiB"),
                                ("kv_format","实际 KV 格式"), ("kv_storage","GPU KV 存储 GiB")])
    if offloads:
        html += table("CPU 卸载明细", "取自 speed 的卸载快照。计数可能包含预热，未提供的字段留空。",
                      offloads, [("rank","Rank"), ("model","模型"), ("policy","策略"), ("calls","完成次数"),
                                 ("h2d","搬入 GPU"), ("cpu_transfers","卸到 CPU"), ("transfer_seconds","累计搬运 s"),
                                 ("sharded_parameters","分片参数数")])
    return html


def reuse_summary(row):
    # Saved paths are <run>/<case>/<phase>, sometimes from a different OS.
    sources = {}
    for phase in PHASES:
        path = row.get(phase + "_reused_from")
        if path:
            parts = path.replace("\\", "/").rstrip("/").split("/")
            folder = "/".join(parts[:-2] if len(parts) >= 3 and parts[-1] == phase else parts)
            sources.setdefault(folder, []).append(phase)
    names = Counter(Path(folder).name for folder in sources)
    labels = []
    for folder, phases in sources.items():
        name = Path(folder).name
        label = folder if names[name] > 1 else name
        if len(phases) < len(PHASES):
            label += f"（{', '.join(phases)}）"
        labels.append(label)
    return " · ".join(labels)


KERNEL_LABELS = {
    "quantize128": "DiT 激活动态量化 BF16 → INT8",
    "gemm128": "DiT INT8 矩阵乘法与分组缩放",
    "vae_fp8_quantize": "VAE 激活动态量化 BF16 → FP8",
    "vae_fp8_gemm": "VAE FP8 矩阵乘法与分块缩放",
    "kv_quant": "写入 KV 时量化为 INT8",
    "kv_dequant": "读取 KV 时反量化",
    "flex": "Flex Attention，可能同时包含 DiT 和 VAE",
}


def kernel_overview(rows, ids):
    common = list(ids)
    if "dit_mode" not in rows[0]:
        common += [("compute","DiT 计算范围"), ("vae_format","VAE 后端")]
    common.append(("operators","算子轮状态"))
    html = ("<section><h2>如何读算子耗时</h2>"
            "<p>每行对应一个 Case。先按卡累计 operators 轮生成一条样本的 GPU 时间，再对有可用 Trace 的卡取平均。"
            "某卡未分到解码窗口时，仍会以 0 参与内核平均。缺少部分卡时请查看逐卡详情，失败轮次仅供排查。</p>"
            "<p>1 秒 = 1,000 毫秒 (ms) = 1,000,000 微秒 (μs)。0 表示未匹配到内核或耗时为零，"
            "— 表示缺数据或不适用。内核可重叠，累计时间不能直接当作生成延迟。端到端收益请看 speed 的 FPS。</p></section>")
    html += table("DiT 线性层",
                  "W 指权重，A 指激活。none 用 W8A16，先将 INT8 权重反量化到 BF16，再做 BF16 线性计算。"
                  "这两步使用通用内核，当前表无法单独计时。W8A8 列为 0 时，DiT 仍有计算开销。"
                  "Group128 将输入激活每 128 个元素分一组量化，"
                  "再做 INT8 矩阵乘法（GEMM）并融合缩放。W8A8 合计 = 激活量化 + INT8 GEMM。"
                  "量化占比 = 激活量化 ÷ W8A8 合计，不代表整个 DiT 的时间占比。",
                  rows, common + [
                      ("mean_quantize128_ms","激活量化 (ms)"), ("mean_gemm128_ms","INT8 GEMM (ms)"),
                      ("mean_dit128_total_ms","W8A8 合计 (ms)"), ("quantize128_pct","激活量化占比 (%)")])
    if any("_pixelumm-" in r["case"] for r in rows):
        html += table("VAE 线性层",
                      "Triton 将激活按行每 128 个元素量化，使用原始 128×128 分块权重做 FP8 矩阵乘法。"
                      "FP8 合计 = 激活量化 + FP8 GEMM。量化占比 = 激活量化 ÷ FP8 合计。"
                      "只统计 MLP 和 Q/O 投影，不含 K/V、注意力或完整解码过程。Triton 列不统计 DeepGEMM 或 BF16 基线。",
                      rows, common + [
                          ("mean_vae_fp8_quantize_ms","激活量化 (ms)"), ("mean_vae_fp8_gemm_ms","Triton FP8 GEMM (ms)"),
                          ("mean_vae_fp8_total_ms","FP8 合计 (ms)"), ("vae_fp8_quantize_pct","激活量化占比 (%)")])
    html += table("KV 缓存与注意力",
                  "KV 写入量化是把键和值压缩后写入 INT8 缓存，读取反量化是取出后恢复计算精度。"
                  "Flex 按内核名称匹配，可能同时包含 DiT 和 VAE。三列独立统计，均不计入上面的线性层合计。",
                  rows, common + [("kv_precision","KV 存储"), ("mean_kv_quant_ms","写入量化 (ms)"),
                                  ("mean_kv_dequant_ms","读取反量化 (ms)"), ("mean_flex_ms","Flex Attention (ms)")])
    stats = [dict({k: r.get(k) for k, _ in ids}, resolution=r["resolution"], name=name,
                  calls=r.get("sum_"+key+"_calls"), ms=r.get("mean_"+key+"_ms"),
                  us=r.get("pooled_"+key+"_avg_us"))
             for r in rows for key, name in KERNELS.items() if r.get("sum_"+key+"_calls")]
    if stats:
        html += table("各算子调用统计", "只列出有调用的内核。总次数为有记录的各卡调用次数之和。"
                      "每卡累计均值 = 各卡累计耗时之和 ÷ 有记录的卡数。单次均值 = 各卡累计耗时之和 ÷ 总次数。",
                      stats, ids + [("name","内核名称"), ("calls","总次数 (次)"),
                                    ("ms","每卡累计均值 (ms)"), ("us","单次均值 (μs)")])
    return html


def case_detail(root, row, pairs, kernels=None, *, views=None, axes=None):
    folder = root / row["case"]
    world = row["sp"] * row["tp"]
    cards = [("generated_fps", "生成 FPS"), ("realtime_ratio", "实时倍率"),
             ("peak_allocated_gib", "峰值显存 GiB"), ("max_q_slots", "最大 Q 位置"),
             ("max_kv_slots", "最大 KV 位置")]
    if views:
        cards[1] = ("seconds", "总耗时 s")
    html = f'<h2>#{row["id"]}　{row["resolution"]} · {escape(row["config"])}</h2>'
    html += "<header>" + "".join(f"<article>{label}<strong>{display(row.get(k))}</strong></article>"
                                  for k, label in cards) + "</header>"
    html += table("运行状态", "目录 " + escape(row["case"]), [row],
                  [("speed", "测速"), ("modules", "模块"), ("operators", "算子与通信"), ("notes", "诊断")])
    related = [p for p in pairs if row["case"] in (p["baseline_case"], p["target_case"])]
    html += vae_comparisons(views, related, axes) if views else quant_table(related)
    if kernels:
        html += table("逐卡线性层汇总", "Rank 是 GPU 进程编号。每项合计只包含该路径的激活量化和矩阵乘法。"
                      "占比是激活量化耗时除以对应合计，分母为零时留空。",
                      kernels, [("rank","Rank"), ("status","Trace 状态"), ("dit128_total_ms","DiT W8A8 合计 (ms)"),
                                ("quantize128_pct","DiT 激活量化占比 (%)"), ("vae_fp8_total_ms","VAE Triton FP8 合计 (ms)"),
                                ("vae_fp8_quantize_pct","VAE 激活量化占比 (%)")])
        details = [dict(rank=r["rank"], name=label, meaning=KERNEL_LABELS[key],
                        calls=r.get(key+"_calls"), ms=r.get(key+"_ms"), us=r.get(key+"_avg_us"))
                   for r in kernels if r["status"] == "ok" for key, label in KERNELS.items()]
        html += table("逐卡内核明细", "调用次数是此卡在算子轮中的内核启动次数。累计为所有调用的 GPU 时间之和，"
                      "单次平均 = 累计毫秒 × 1,000 ÷ 调用次数。0 次表示没有匹配，不能据此判断其他后端耗时。",
                      details, [("rank","Rank"), ("name","内核名称"), ("meaning","含义"), ("calls","调用次数 (次)"),
                                ("ms","累计 (ms)"), ("us","单次平均 (μs)")])
    reused = [dict(phase=p, source=row[p+"_reused_from"]) for p in PHASES if row.get(p+"_reused_from")]
    if reused:
        html += table("旧结果来源", "这些轮次复用已有测量，未重新推理。", reused,
                      [("phase", "轮次"), ("source", "来源目录")])
    statuses = {row[p] for p in PHASES}
    if "UNSUPPORTED" in statuses and statuses <= {"UNSUPPORTED", "无记录"}:
        return html + "<section><p>原生稀疏注意力要求 cache_txt=True，实验一跳过 ChunkAR + Sparse，未执行推理。</p></section>"
    hint = ("实验一为整片解码，逐块 AR 计时不含最终 VAE 解码。"
            if "rollout" in row else "文本和 VAE 的 1 表示开启 CPU 卸载。首帧从 AR 开始计时。空值表示没有记录。")
    decode = [] if "rollout" in row else [("first_frame_ar_s","首帧 s"), ("blocking_decode_s","阻塞解码 s"),
                                          ("overlap","Tile 重叠 px")]
    html += table("配置与生成结果", hint,
                  [row], [("actual_hw","实际尺寸"), ("seed","Seed"), ("steps","去噪步数"), ("frames","输出帧"),
                          ("playback_fps","播放 FPS"), ("seconds","总秒数"), *decode,
                          ("segments","段数"), ("chunks","块数"), ("tokens_per_latent","每 latent 的 Token")])
    html += (f'<section><h2>序列长度</h2><p>Segment latent 长度　{display(row.get("segment_latents"))}</p>'
             f'<p>Chunk latent 长度　{display(row.get("chunk_latents"))}</p>'
             f'<p>输入哈希　{display(row.get("prompt_sha256"))}</p></section>')
    html += rank_details(folder, row, world)
    ranks = [(f"rank{i}_ar_ms", f"R{i} ms") for i in range(world)]
    sections = [
        ("speed", "segments.csv", "Segment 明细", "长度以 latent 帧计。右侧为每张卡的段内 AR 累计毫秒数。",
         [("segment","段"), ("latents","长度"), ("input_frames","输入帧"), ("chunks","块数"),
          ("video_tokens","视频 Token"), *ranks]),
        ("speed", "chunks.csv", "Chunk 明细", "高亮为最大 Q。Q = 视频 Token + 文本槽位，有效 Q 扣除文本填充。"
         "历史缓存计入 KV。长度为全局逻辑值。流式 AR 时间包含分段解码。",
         [("segment","段"), ("chunk","块"), ("chunk_latents","长度"), ("video_tokens","视频 Token"),
          ("text_slots","文本槽位"), ("valid_text_tokens","有效文本"), ("q_slots","Q"), ("valid_q_tokens","有效 Q"),
          ("history_slots","历史"), ("kv_slots","KV"), ("start_latent","起点"), ("end_latent","终点"), *ranks]),
        ("modules", "rank_stages.csv", "逐卡模块耗时", "包含时间覆盖子阶段，独占时间已扣除子阶段。显存为本卡样本峰值。",
         [("rank","Rank"), ("stage","阶段"), ("calls","次数"), ("inclusive_s","包含 s"),
          ("exclusive_s","独占 s"), ("exclusive_pct","独占 %"), ("rank_total_s","样本 s"),
          ("rank_peak_allocated_gib","峰值 GiB")]),
        ("operators", "communication.csv", "逐卡 GPU 通信", "时间单位为毫秒。SP 发送量不覆盖 TP。仅通信时间不等于可消除的延迟。",
         [("rank","Rank"), ("kernel_union_ms","忙碌 (ms)"), ("nccl_kernel_count","NCCL 次数"), ("nccl_union_ms","NCCL (ms)"),
          ("overlap_other_kernels_ms","重叠 (ms)"), ("nccl_only_ms","仅通信 (ms)"), ("nccl_pct_kernel_busy","忙碌占比 %"),
          ("sp_all_to_all_calls","SP 次数"), ("sp_all_to_all_send_bytes","SP 发送字节")])]
    for phase, name, title, hint, columns in sections:
        data, warning = detail_csv(folder / phase / name, [columns[0][0], columns[1][0]])
        if row[phase] != "ok":
            hint = f"本轮状态为 {display(row[phase])}，已有数据仅供排查。 " + hint
        if warning:
            html += f"<section><h2>{title}</h2><p>{hint}</p><p>{warning}</p></section>"
            continue
        for item in data:
            for key, _ in columns:
                if key.endswith(("_s", "_ms", "_pct", "_gib")) and item.get(key):
                    try:
                        item[key] = f"{number(item[key]):.5f}".rstrip("0").rstrip(".")
                    except ValueError:
                        item[key] = None
        html += table(title, hint, data, columns, peak_q=row.get("max_q_slots"))
    if views:
        return html
    html += table("本组参与的对照", "加速比 = 目标 FPS ÷ 基准 FPS，显存差 = 目标减基准。",
                  related, [("comparison","变量"), ("baseline","基准"), ("target","目标"),
                            ("baseline_fps","基准 FPS"), ("target_fps","目标 FPS"), ("speedup","加速比 (×)"),
                            ("delta_gib","显存差 GiB"), ("status","可比性")])
    return html


def benchmark_tables(rows, pairs, ids, kernels, sequence_run):
    page = ""
    page += quant_table(pairs)
    if sequence_run:
        page += table("BenchSeq · 长短输入的加速收益",
                      "每行列出基准配置。加速比为同一输入下目标 FPS ÷ 基准 FPS，大于 1 表示加速。"
                      "除最后的组合对照外，每对只改一项。显存差为目标减基准，负数表示节省。",
                      sequence_gains(pairs),
                      [("comparison","变化"), ("compute","基准计算"), ("kv","基准 KV"), ("attention","基准注意力")] +
                      [(seq + "_" + key, label + title) for seq, label in (("short","短"), ("long","长"))
                       for key, title in (("ids","编号"), ("speedup","加速比 (×)"), ("delta_gib","显存差 GiB"), ("status","状态"))])
        page += table("实测序列长度与生成速度",
                      "short 和 long 是输入标签。文本和视频 Token 按段求和，最大有效 Q 是单段有效文本加视频 Token。"
                      "最大 Q 和 KV 槽位包含预留空间。不同输入间的差异也可能来自内容、段数或时长。",
                      rows, ids + [("compute","计算"), ("kv_precision","KV"), ("attention","注意力"),
                      ("sparse_ranks","稀疏调用卡数"), ("speed","测速"), ("generated_fps","FPS"),
                      ("realtime_ratio","实时倍率 (×)"), ("seconds","秒"), ("frames","帧数"), ("segments","段数"),
                      ("segment_latents","段长"), ("text_tokens","有效文本 Token"), ("video_tokens","视频 Token"),
                      ("max_valid_q","最大有效 Q"), ("max_q_slots","最大 Q 槽位"), ("max_kv_slots","最大 KV 槽位")])
    if "rollout" in rows[0]:
        page += table("5090 实验一 · SegAR 与 ChunkAR", "固定编号包含两组原生不支持的 ChunkAR + Sparse。"
                      "每个尺寸以 SegAR Dense 为基准，分别比较稀疏注意力和分块生成。块长单位为 latent 帧。",
                      rows, ids + [("config","配置"), ("speed","测速"), ("generated_fps","FPS"),
                                   ("seconds","秒"), ("peak_allocated_gib","峰值 GiB"), ("segments","段数"),
                                   ("chunks","块数"), ("tokens_per_latent","每 latent 的 Token"),
                                   ("segment_latents","段长"), ("chunk_latents","块长"),
                                   ("max_q_slots","最大 Q"), ("max_kv_slots","最大 KV")])
    if "dit_precision" in rows[0]:
        for r in rows:
            r["reused_phases"] = ", ".join(p for p in PHASES if r.get(p+"_reused_from"))
            r["reuse_sources"] = reuse_summary(r)
        if "compute" in rows[0]:
            title = "BenchINT8 · DiT 计算精度对照"
            hint = ("none 为 W8A16 基线。img_mlp 仅对图像 MLP 启用 W8A8，all_linear 覆盖全部受支持的 INT8 线性层。"
                    "计算范围来自实验配置，KV 列表示缓存存储精度。")
            extra = [("compute", "W8A8 范围"), ("vae_format", "PixelUMM 精度")]
            if sequence_run:
                title = "BenchSeq · 配置和逐卡审计"
                extra.extend([("attention", "注意力"), ("storage_verified_ranks", "KV 格式确认卡数")])
            if kernels:
                page += kernel_overview(rows, ids)
        else:
            title = "Bench3 · 量化与并行实验"
            hint = ("精度列为请求的存储格式，DiT 线性层与 Attention 仍用 BF16 计算。"
                    "用卡数为 SP × TP。TP 仅使用 BF16 权重。审计卡数来自实际 INT8 KV 记录，缺失值不代表零。")
            extra = []
        gamma = []
        if any(r["history"] == "temporal_context" for r in rows):
            gamma = [("gamma","采样指数 γ（无量纲）")]
            hint += " γ 仅用于 temporal_context。1 为均匀采样，大于 1 偏向近期，0 到 1 之间偏向早期。"
        hint += (" SP、TP 分别是序列和张量并行度。帧预算按 latent 帧计，recent 按对应的 Token 容量保留最近历史。"
                 "文本和 VAE 卸载开关中，1 表示启用。DiT 的 phase、decode、off 分别表示分阶段卸载、解码时卸载、关闭。"
                 "确认卡数来自逐卡审计。CPU 归档是历史采样占用，单卡最大 KV 存储取各卡缓存占用最大值。")
        page += table(title, hint, rows, ids + extra + [("sp","SP（卡）"), ("tp","TP（卡）"), ("dit_precision","DiT 权重"), ("kv_precision","KV"), ("history","历史策略"),
                                   ("past_frames","预算（latent 帧）"), *gamma, ("history_verified_ranks","策略确认卡数"),
                                   ("cpu_archive_gib_sum","CPU 归档合计 GiB"), ("stream","流式"),
                                   ("text_cpu","文本卸载"), ("dit_cpu","DiT 卸载"), ("vae_cpu","VAE 卸载"),
                                   ("reuse_sources","复用来源文件夹"), ("speed","测速"), ("generated_fps","FPS"),
                                   ("peak_allocated_gib","峰值 GiB"), ("kv_int8_verified_ranks","INT8 KV 确认卡数"),
                                   ("max_gpu_kv_storage_gib","单卡最大 KV 存储 GiB")])
    hint = "同尺寸按 FPS 降序。最高值仅作定位，比较前核对实际尺寸、输入和卡数。"
    decode = []
    if "rollout" not in rows[0]:
        hint += "文本与 VAE 的 1 表示开启卸载。首帧从 AR 开始计时，空白不代表零。"
        decode = [("first_frame_ar_s","首帧 s"), ("blocking_decode_s","阻塞解码 s")]
    page += table("01　生成速度与显存", hint,
                  sorted(rows, key=lambda r: (-r["height"], -r.get("generated_fps", 0))),
                  ids + [("config","配置"), ("speed","测速"), ("actual_hw","实际尺寸"), ("generated_fps","FPS"),
                         ("realtime_ratio","实时倍率 (×)"), ("peak_allocated_gib","峰值 GiB"), ("seconds","秒"),
                         *decode,
                         ("max_q_slots","最大 Q"), ("max_kv_slots","最大 KV")])
    return page


def render(root, rows, pairs, warnings, kernels=None, *, case_dir=None):
    ids = [("id", "编号"), ("resolution", "请求尺寸")]
    sequence_run = "sequence" in rows[0]
    if sequence_run:
        ids.append(("sequence", "输入"))
    vae_run = not sequence_run and "_pixelumm-" in rows[0]["case"]
    views = vae_views(rows) if vae_run else None
    axes = VAE_AXES + [(k, label) for k, label in VAE_CONTEXT if vae_run and len({r.get(k) for r in rows}) > 1]
    valid = [r for r in rows if r["speed"] == "ok"]
    bad = [r for r in rows if r["notes"] or any(r[p] != "ok" for p in PHASES)]
    cards = []
    for res, seq in dict.fromkeys((r["resolution"], r.get("sequence")) for r in rows if not vae_run):
        group = [r for r in valid if r["resolution"] == res and r.get("sequence") == seq]
        if seq:
            res += " · " + seq
        best = max(group, key=lambda r: r["generated_fps"], default=None)
        if best:
            text = f'#{best["id"]} · {best["generated_fps"]:.2f} FPS'
            info = f'{len(group)} 组测速成功 · {sum(r["realtime_ratio"] >= 1 for r in group)} 组平均吞吐达标'
        else:
            text, info = "暂无有效测速", "检查下方状态表"
        cards.append(f"<article>{res} / 最高观测值<strong>{text}</strong>{info}</article>")
    for r in rows:
        if "rollout" in r:
            mode = "SegAR" if r["rollout"] == "seg_ar" else "ChunkAR"
            attention = "Sparse" if r["sparse"] else "Dense"
            r["config"] = f'{mode} · {attention} · SP{r["sp"]} TP{r["tp"]}'
            continue
        r["config"] = (f'SP{r["sp"]} TP{r["tp"]} · ' + ("流式" if r["stream"] else "整片")
                       + f' · 文本{int(r["text_cpu"])} DiT {r["dit_cpu"]} VAE{int(r["vae_cpu"])} · Tile {r["tile"]}')
        if "dit_precision" in r:
            r["config"] = (f'权重 {r["dit_precision"].upper()} / KV {r["kv_precision"].upper()} · '
                           + r["config"] + f' · 历史 {r["history"]}')
            if r["past_frames"] is not None:
                r["config"] += f' / {r["past_frames"]} 帧'
            if r["history"] == "temporal_context" and r["gamma"] is not None:
                r["config"] += f' / γ={r["gamma"]}'
            if "compute" in r:
                mode = "W8A16 (none)" if r["compute"] == "none" else f'W8A8 ({r["compute"]})'
                r["config"] = mode + " · PixelUMM " + r["vae_format"].upper() + " · " + r["config"]
                if sequence_run:
                    r["attention"] = "Sparse" if r["sparse"] else "Dense"
                    r["config"] = f'{r["sequence"]} · {r["attention"]} · ' + r["config"]
    if views:
        rows = list(views.values())
        ids = [("id", "编号")] + axes
    options = "".join(f"<option>{v}</option>" for v in dict.fromkeys(r["resolution"] for r in rows))
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Hy-Nomas 离线实验</title>
<style>
body{background:#f2f5f9;color:#162d44;font:15px/1.55 system-ui,sans-serif;margin:3vw auto;width:94%;max-width:1550px}
h1,h2,p{margin:0 0 10px}h2{font-size:19px}p,article{color:#51667b}header{display:flex;gap:14px;flex-wrap:wrap}
section,article{border:1px solid #dde5ee;background:white;border-radius:12px;padding:18px;margin-top:16px}
article{flex:1;min-width:215px;border-top:4px solid #008578}strong{display:block;font-size:25px;color:#103e4c}
.scroll{overflow:auto;max-height:65vh}table{border-collapse:separate;border-spacing:0;width:100%;font-size:14px;
font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right}td,th{padding:8px 10px;border-bottom:1px solid #e5ebf1}
th{background:#233d56;color:white;position:sticky;top:0}tr:hover{background:#f0f7ff}.good{color:#007362;background:#e6f6ee}
.warn{color:#923809;background:#fff1dd}.note{white-space:normal;text-align:left;min-width:290px;overflow-wrap:anywhere}
select{font:inherit;padding:5px;margin:15px 0}td:first-child{font-weight:bold;position:sticky;left:0;background:white}
nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:16px 0;padding:12px 16px;background:#dce9f3;border-radius:12px}
nav select{flex:1;min-width:170px;max-width:100%;margin:0;padding:9px;border:1px solid #acc4d8;border-radius:6px}
button{background:#233d56;color:white;border:0;border-radius:6px;padding:10px 14px;cursor:pointer}
button:disabled{opacity:.4;cursor:default}.peak{background:#baeee0;color:#064c40;font-weight:700}
details{padding:8px;border-top:1px solid #dde5ee}summary{cursor:pointer}pre{overflow:auto;background:#f2f5f9;padding:12px}
#detail p{overflow-wrap:anywhere}th{z-index:1}#detail td:first-child{text-align:left}
.ranking h3{margin:24px 0 4px}.ranking label{font-size:19px;font-weight:700}
.ranking .bar{text-align:left;white-space:normal;overflow-wrap:anywhere;min-width:160px;max-width:510px;
background:linear-gradient(to right,#cdeee9 var(--bar),transparent var(--bar))}
.ranking label{display:block;position:sticky;top:0;background:white;z-index:2}
.ranking select{margin:8px 0}.ranking details{margin-top:10px}
@media(max-width:650px){nav select{flex-basis:100%}article{min-width:100px}strong{font-size:21px}section{padding:12px}}
</style><body><h1>Hy-Nomas · 离线推理实验</h1>"""
    header = page
    choices = "".join(f'<option value="case-{i}">#{r["id"]} · {r["resolution"]} · {escape(r["config"])}'
                      f' · 测速 {display(r["speed"])}</option>' for i, r in enumerate(rows))
    page += ('<nav><label for="case-select">选择 Case</label><select id="case-select">'
             '<option value="">全部实验概览</option>' + choices + '</select>'
             '<button id="prev" disabled>上一组</button><button id="next">下一组</button>'
             '<button id="home" disabled>返回概览</button></nav><main id="overview">')
    page += (f'<p>{escape(root.name)} · {datetime.now():%Y-%m-%d %H:%M} · {len(rows)} 组 · '
             f'{len(valid)} 组测速成功 · {sum(all(r[p]=="ok" for p in PHASES) for r in rows)} 组三轮可读</p>'
             f'<header>{"".join(cards)}</header>')
    page += "".join(f'<p class="warn">{escape(w)}</p>' for w in dict.fromkeys(warnings))
    if not views:
        page += f'<label>表格按请求尺寸筛选 <select id="res"><option value="">全部</option>{options}</select></label>'
    if views:
        bad = [views[r["case"]] for r in bad]
        page += vae_overview(views, pairs, kernels, axes)
    else:
        page += benchmark_tables(rows, pairs, ids, kernels, sequence_run)
    if not views or bad:
        if views:
            page += f"<details><summary>需要核查的实验（{len(bad)} 组）</summary>"
        page += table("需要核查的轮次" if views else "02　需要核查的轮次", "无记录可能是仅测速或尚未启动。未完成可能仍在运行。错误分类来自日志末尾和汇总信息，请核对 实验名/轮次/run.log。",
                      bad, ids + [("speed","speed"), ("modules","modules"), ("operators","operators"), ("notes","诊断与缺失"), ("case","实验名")])
        if views:
            page += "</details>"
    if views:
        page += "<details><summary>模块耗时与 GPU 通信</summary>"
    else:
        page += table("03　成对比较", "加速比为目标 FPS ÷ 基准 FPS，显存差为目标减基准。负显存差表示节省显存。仅使用成功且输入签名匹配的 speed。",
                      pairs, ([("sequence","输入")] if sequence_run else []) +
                             [("resolution","尺寸"), ("comparison","变量"), ("baseline","基准"), ("target","目标"),
                              ("baseline_fps","基准 FPS"), ("target_fps","目标 FPS"), ("speedup","加速比 (×)"),
                              ("fps_change_pct","FPS 变化 %"), ("delta_gib","显存差 GiB"), ("status","可比性")])
    page += table("各组最慢进程的模块耗时" if views else "04　各组最慢进程的模块耗时", "单位为秒。按 modules 总耗时选卡，展示该卡扣除嵌套阶段的耗时。流式解码可能绕过 VAE 计时。未归因包含采集开销。",
                  [r for r in rows if r["modules"] == "ok"], ids + [("module_rank","Rank"), ("module_total_s","总秒数"),
                  ("top_stage","最大分组"), ("top_pct","占比 %")] + [(k+"_s", v + " (s)") for k,v in LABELS.items()])
    page += table("GPU 通信" if views else "05　GPU 通信", "前四项按卡平均，时间为毫秒。仅通信时间不能直接视为可消除的延迟。SP 逻辑发送量不覆盖 TP。",
                  [r for r in rows if r["operators"] == "ok"], ids + [("avg_nccl_union_ms","NCCL (ms)"),
                  ("avg_overlap_other_kernels_ms","重叠 (ms)"), ("avg_nccl_only_ms","仅通信 (ms)"), ("avg_nccl_pct_kernel_busy","忙碌占比 %"),
                  ("nccl_only_max_ms","最大仅通信 (ms)"), ("nccl_rank","对应 Rank"), ("avg_sp_send_gib","每卡 SP 发送 GiB")])
    if views:
        page += "</details>"
    filenames = [f'case-{r["id"]}.html' if str(r["id"]).isdigit() else f'unknown-{i}.html'
                 for i, r in enumerate(rows)]
    if case_dir:
        links = "".join(f'<li><a href="cases/{name}">#{r["id"]} · {r["resolution"]} · {escape(r["config"])}</a></li>'
                        for name, r in zip(filenames, rows))
        page = page.replace('<main id="overview">', '<details><summary>直接打开单个 Case（独立 HTML）</summary>'
                            f'<ul>{links}</ul></details><main id="overview">', 1)
    page += '</main><main id="detail" hidden></main>'
    rank_script = """<script>
    document.addEventListener('change', function(event) {
        if (!event.target.matches('.rank-select')) return;
        const panels = event.target.closest('.ranking').querySelectorAll('[data-rank]');
        for (const panel of panels) panel.hidden = panel.dataset.rank !== event.target.value;
    });
    </script>"""
    templates = []
    for i, r in enumerate(rows):
        body = case_detail(root, r, pairs, (kernels or {}).get(r["case"]), views=views, axes=axes)
        if case_dir:
            nav = '<nav><a href="../index.html">返回概览</a>'
            if i:
                nav += f'<a href="{filenames[i-1]}">上一组</a>'
            if i + 1 < len(rows):
                nav += f'<a href="{filenames[i+1]}">下一组</a>'
            standalone = (header + nav + '</nav><main id="detail">' + body + '</main>'
                          '<noscript><style>[data-rank][hidden]{display:block}.rank-select{display:none}</style></noscript>'
                          + rank_script + '</body></html>')
            (case_dir / filenames[i]).write_text(standalone, encoding="utf-8")
        templates.append(f'<template id="case-{i}">{body}</template>')
    return page + "".join(templates) + rank_script + """<script>
    const byId = id => document.getElementById(id);
    const picker = byId('case-select'), detail = byId('detail');
    function show(index) {
        if (index < 0 || index >= picker.options.length) index = 0;
        const source = index && byId(picker.options[index].value);
        if (index && !source) return;
        picker.selectedIndex = index;
        detail.textContent = '';
        if (index) detail.appendChild(source.content.cloneNode(true));
        byId('overview').hidden = index !== 0;
        detail.hidden = index === 0;
        byId('home').disabled = !index;
        byId('prev').disabled = index <= 1;
        byId('next').disabled = index === picker.options.length - 1;
    }
    picker.onchange = () => show(picker.selectedIndex);
    byId('prev').onclick = () => show(picker.selectedIndex - 1);
    byId('next').onclick = () => show(picker.selectedIndex + 1);
    byId('home').onclick = () => show(0);
    if (byId('res')) byId('res').onchange = function() {
        document.querySelectorAll('#overview tbody tr').forEach(r=>r.hidden=!!this.value&&r.dataset.res!==this.value);
    };
    show(picker.selectedIndex);
    </script></body></html>"""


def export(root, *, fast=False):
    print(f"Loading {root}", flush=True)
    cases, numbers, records, warnings = load_run(root)
    print(f"Summarizing {len(cases)} cases", flush=True)
    mapped = {c: summarize(root, c, numbers.get(c.label, "?"), records) for c in cases}
    rows = list(mapped.values())
    if "sequence" in rows[0]:
        measured = {r["sequence"]: r for r in rows if r["speed"] == "ok" and "max_valid_q" in r}
        if len(measured) == 2:
            short, long = measured["short"], measured["long"]
            if short["prompt_sha256"] == long["prompt_sha256"]:
                warnings.append("长短输入实际使用了相同的 prompt，请检查文件和截断设置。")
            if long["max_valid_q"] <= short["max_valid_q"]:
                warnings.append("长输入的最大有效 Q 未超过短输入，请结合总 Token、段数和实际帧数解读。")
    for row in rows:
        if "compute" in row:
            row.setdefault("vae_format", "bf16")
    pairs = comparisons(cases, mapped)
    output = root / "report"
    output.mkdir(exist_ok=True)
    kernels = {}
    if "compute" in rows[0]:
        quick = output / "quick"
        quick.mkdir(exist_ok=True)
        write_report(root, quick, rows, pairs, warnings + ["快速报告未解析 GPU Trace。"], {})
        print(f"Quick report ready: {quick / 'index.html'}", flush=True)
        if fast:
            return
        for i, row in enumerate(rows, 1):
            print(f"[{i}/{len(rows)}] Trace case {row['id']}", flush=True)
            kernels[row["case"]] = case_kernels(root, row)
    write_report(root, output, rows, pairs, warnings, kernels)


def write_report(root, output, rows, pairs, warnings, kernels):
    case_dir = output / "cases"
    case_dir.mkdir(exist_ok=True)
    page = render(root, rows, pairs, warnings, kernels, case_dir=case_dir)
    extra_tables = []
    gains = [p for p in pairs if "module_status" in p]
    if gains:
        extra_tables.append(("quant_gains.csv", gains, ["comparison", "resolution", "baseline", "target",
                             "speedup", "dit_cache_speedup", "vae_speedup", "saved_s", "saved_gib",
                             "status", "module_status", "baseline_dit_cache_s", "target_dit_cache_s",
                             "baseline_vae_s", "target_vae_s"]))
    if "sequence" in rows[0]:
        extra_tables.append(("sequence_gains.csv", sequence_gains(pairs),
                             ["comparison", "compute", "kv", "attention", "short_ids", "short_speedup",
                              "long_ids", "long_speedup", "short_delta_gib", "long_delta_gib"]))
    if kernels:
        extra_tables.append(("kernels.csv", [rank for group in kernels.values() for rank in group],
                             ["id", "rank", "status", "compute", "vae_format", "quantize128_pct"] +
                             [key + suffix for key in KERNELS for suffix in ("_calls", "_ms", "_avg_us")]))
    for name, data, fields in [
        *extra_tables,
        ("results.csv", rows, ["id", "resolution", "config", *PHASES, "generated_fps", "realtime_ratio",
                               "peak_allocated_gib", "seconds", "first_frame_ar_s", "blocking_decode_s",
                               "top_stage", "top_pct", "avg_nccl_only_ms", "notes", "case",
                               "height", "width", "tile", "stream", "text_cpu", "dit_cpu", "vae_cpu",
                               "sp", "tp", "overlap", *SIGNATURE, "segments", "chunks", "tokens_per_latent",
                               "max_q_slots", "max_kv_slots", "module_rank", "module_total_s",
                               *(k + "_s" for k in LABELS), "nccl_rank", "nccl_only_max_ms",
                               "avg_nccl_union_ms", "avg_overlap_other_kernels_ms",
                               "avg_nccl_pct_kernel_busy", "avg_sp_send_gib"]),
        ("comparisons.csv", pairs, ["comparison", "resolution", "baseline", "target", "status",
                                    "baseline_fps", "target_fps", "speedup", "fps_change_pct", "delta_gib",
                                    "baseline_case", "target_case"])
    ]:
        keys = list(dict.fromkeys(fields + [k for row in data for k in row]))
        with (output / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            for row in data:
                writer.writerow({k: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                                 else v for k, v in row.items()})
    (output / "index.html").write_text(page, encoding="utf-8")
    for warning in dict.fromkeys(warnings):
        print(warning)
    for phase in PHASES:
        print(phase, dict(Counter(r[phase] for r in rows)))
    print(output / "index.html", output / "results.csv", output / "comparisons.csv", sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="benchmark_5090, bench2, bench3, benchint8, benchint8vae or benchseq output directory")
    parser.add_argument("--fast", action="store_true", help="INT8: only write report/quick, skipping Chrome traces")
    try:
        args = parser.parse_args()
        export(args.root, fast=args.fast)
    except IO_ERRORS as exc:
        parser.error(str(exc))
