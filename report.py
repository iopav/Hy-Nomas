"""Summarize a bench2 run offline: python report.py output/b2"""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, replace
from datetime import datetime
from html import escape
import json
import math
from pathlib import Path
import re
from statistics import mean

import bench2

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


def load_run(root):
    rows, warnings = {}, []
    manifest = root / "bench2.json"
    settings = {}
    if manifest.exists():
        try:
            settings = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(settings, dict):
                raise ValueError("无效配置")
        except IO_ERRORS as e:
            settings = {}
            warnings.append(f"bench2.json 读取失败 {e}")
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
    tile = int(settings.get("tile", 0))
    all_cases = list(bench2.matrix("all", tile))
    numbers = {c.label: i for i, c in enumerate(all_cases, 1)}
    cases = {}
    if settings:
        if settings.get("case") is not None:
            i = int(settings["case"])
            if not 1 <= i <= len(all_cases):
                raise ValueError("bench2.json 的编号超出范围")
            c = all_cases[i-1]
            cases[c.label] = c
        else:
            cases = {c.label: c for c in bench2.matrix(settings.get("suite", "all"), tile)}
    else:
        warnings.append("无有效 bench2.json，仅列出已发现的配置，无法确定原计划范围。")
    observed = {k[0] for k in rows} | {p.name for p in root.glob("*_dit-*_tile*") if p.is_dir()}
    for label in sorted(observed - cases.keys()):
        m = re.fullmatch(r"(\d+)x(\d+)_sp(\d+)_tp(\d+)_stream([01])_text([01])_dit-(phase|decode|off)_vae([01])_tile(\d+)", label)
        if not m:
            warnings.append(f"忽略未知配置 {label}")
            continue
        h, w, sp, tp, stream, text, dit, vae, size = m.groups()
        cases[label] = bench2.Case(int(h), int(w), int(size), stream == "1", text == "1",
                                   dit, vae == "1", int(sp), int(tp))
    if not cases:
        raise ValueError("找不到 bench2 配置，请指定包含 bench2.json 或 summary.csv 的结果目录")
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
    if any(int(r["nccl_kernel_count"]) <= 0 for r in data):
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
    notes = []
    for phase in PHASES:
        path = root / case.label / phase
        row = records.get((case.label, phase), {})
        status = row.get("status") or ("未完成" if path.exists() else "无记录")
        error = row.get("error") or row.get("reason") or ""
        if status == "ok":
            try:
                world = case.sp * case.tp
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
    out["notes"] = " | ".join(notes)
    return out


def comparisons(cases, rows):
    """Compare only matching cases, retaining unavailable pairs in the table."""
    pairs = []
    for c in cases:
        candidates = []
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
        if c.tile:
            candidates.append((f"Tile 0 → {c.tile}", replace(c, tile=0)))
        for name, base in candidates:
            if base not in rows:
                continue
            a, b = rows[base], rows[c]
            pair = dict(comparison=name, resolution=b["resolution"], baseline=a["id"], target=b["id"],
                        baseline_fps=a.get("generated_fps"), target_fps=b.get("generated_fps"),
                        baseline_case=base.label, target_case=c.label)
            if a["speed"] != "ok" or b["speed"] != "ok":
                pair["status"] = f'{a["speed"]} → {b["speed"]}'
            elif any(a.get(k) in (None, "") or a.get(k) != b.get(k) for k in (*SIGNATURE, "overlap")):
                pair["status"] = "输入或尺寸不一致 / 信息不全"
            else:
                ratio = b["generated_fps"] / a["generated_fps"]
                pair.update(status="ok", speedup=ratio, fps_change_pct=(ratio - 1) * 100)
                if all("peak_allocated_gib" in r for r in (a, b)):
                    pair["delta_gib"] = b["peak_allocated_gib"] - a["peak_allocated_gib"]
            pairs.append(pair)
    return pairs



def display(value):
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.2f}"
    return escape(str(value))


def table(title, subtitle, rows, columns):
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
            cells.append(f'<td class="{style}">{display(value)}</td>')
        body.append(f'<tr data-res="{row["resolution"]}">' + "".join(cells) + "</tr>")
    return (f"<section><h2>{title}</h2><p>{subtitle}</p>" +
            (f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
             if body else "<p>没有符合条件的记录。</p>") + "</section>")


def render(root, rows, pairs, warnings):
    ids = [("id", "编号"), ("resolution", "请求尺寸")]
    valid = [r for r in rows if r["speed"] == "ok"]
    bad = [r for r in rows if r["notes"] or any(r[p] != "ok" for p in PHASES)]
    cards = []
    for res in dict.fromkeys(r["resolution"] for r in rows):
        group = [r for r in valid if r["resolution"] == res]
        best = max(group, key=lambda r: r["generated_fps"], default=None)
        if best:
            text = f'#{best["id"]} · {best["generated_fps"]:.2f} FPS'
            info = f'{len(group)} 组测速成功 · {sum(r["realtime_ratio"] >= 1 for r in group)} 组平均吞吐达标'
        else:
            text, info = "暂无有效测速", "检查下方状态表"
        cards.append(f"<article>{res} / 最高观测值<strong>{text}</strong>{info}</article>")
    for r in rows:
        r["config"] = (f'SP{r["sp"]} TP{r["tp"]} · ' + ("流式" if r["stream"] else "整片")
                       + f' · 文本{int(r["text_cpu"])} DiT {r["dit_cpu"]} VAE{int(r["vae_cpu"])} · Tile {r["tile"]}')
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
</style><body><h1>Hy-Nomas · 离线推理实验</h1>"""
    page += (f'<p>{escape(root.name)} · {datetime.now():%Y-%m-%d %H:%M} · {len(rows)} 组 · '
             f'{len(valid)} 组测速成功 · {sum(all(r[p]=="ok" for p in PHASES) for r in rows)} 组三轮可读</p>'
             f'<header>{"".join(cards)}</header>')
    page += "".join(f'<p class="warn">{escape(w)}</p>' for w in dict.fromkeys(warnings))
    page += f'<label>表格按请求尺寸筛选 <select id="res"><option value="">全部</option>{options}</select></label>'
    page += table("01　生成速度与显存", "同尺寸按 FPS 降序。最高值仅作定位，比较前核对实际尺寸、输入和卡数。文本与 VAE 的 1 表示开启卸载。首帧从 AR 开始计时，空白不代表零。",
                  sorted(rows, key=lambda r: (-r["height"], -r.get("generated_fps", 0))),
                  ids + [("config","配置"), ("speed","测速"), ("actual_hw","实际尺寸"), ("generated_fps","FPS"),
                         ("realtime_ratio","实时倍率"), ("peak_allocated_gib","峰值 GiB"), ("seconds","秒"),
                         ("first_frame_ar_s","首帧 s"), ("blocking_decode_s","阻塞解码 s"), ("max_kv_slots","最大 KV")])
    page += table("02　需要核查的轮次", "无记录可能是仅测速或尚未启动。未完成可能仍在运行。错误分类来自日志末尾和汇总信息，请核对 实验名/轮次/run.log。",
                  bad, ids + [("speed","speed"), ("modules","modules"), ("operators","operators"), ("notes","诊断与缺失"), ("case","实验名")])
    page += table("03　成对比较", "加速比为目标 FPS ÷ 基准 FPS，显存差为目标减基准。负显存差表示节省显存。仅使用成功且输入签名匹配的 speed。",
                  pairs, [("resolution","尺寸"), ("comparison","变量"), ("baseline","基准"), ("target","目标"),
                          ("baseline_fps","基准 FPS"), ("target_fps","目标 FPS"), ("speedup","加速比"),
                          ("fps_change_pct","FPS 变化 %"), ("delta_gib","显存差 GiB"), ("status","可比性")])
    page += table("04　各组最慢进程的模块耗时", "单位为秒。按 modules 总耗时选卡，展示该卡扣除嵌套阶段的耗时。流式解码可能绕过 VAE 计时。未归因包含采集开销。",
                  [r for r in rows if r["modules"] == "ok"], ids + [("module_rank","Rank"), ("module_total_s","总秒数"),
                  ("top_stage","最大分组"), ("top_pct","占比 %")] + [(k+"_s", v) for k,v in LABELS.items()])
    page += table("05　GPU 通信", "前四项按卡平均，时间为毫秒。仅通信时间不能直接视为可消除的延迟。SP 逻辑发送量不覆盖 TP。",
                  [r for r in rows if r["operators"] == "ok"], ids + [("avg_nccl_union_ms","NCCL"),
                  ("avg_overlap_other_kernels_ms","重叠"), ("avg_nccl_only_ms","仅通信"), ("avg_nccl_pct_kernel_busy","忙碌占比 %"),
                  ("nccl_only_max_ms","最大仅通信"), ("nccl_rank","对应 Rank"), ("avg_sp_send_gib","每卡 SP 发送 GiB")])
    return page + """<script>document.getElementById('res').onchange=function(){
    document.querySelectorAll('tbody tr').forEach(r=>r.hidden=!!this.value&&r.dataset.res!==this.value)
    }</script></body></html>"""


def export(root):
    cases, numbers, records, warnings = load_run(root)
    mapped = {c: summarize(root, c, numbers.get(c.label, "?"), records) for c in cases}
    rows = list(mapped.values())
    pairs = comparisons(cases, mapped)
    output = root / "report"
    output.mkdir(exist_ok=True)
    page = render(root, rows, pairs, warnings)
    for name, data, fields in [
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
    parser.add_argument("root", type=Path, help="bench2 output directory")
    try:
        export(parser.parse_args().root)
    except IO_ERRORS as exc:
        parser.error(str(exc))
