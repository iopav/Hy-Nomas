"""Offline CPU-only report for benchlatency.py."""

import csv
import json
import math
from collections import defaultdict
from html import escape
from statistics import mean, median
from benchmark_5090 import write_csv
from latency_guard import trace_progress
from report import rank_top


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def perf(folder):
    files = list(folder.rglob("*.performance.json"))
    if len(files) != 1:
        raise ValueError(f"Expected one performance.json in {folder}, got {len(files)}")
    return read(files[0])


def rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def handoff(p):
    return next(r for r in p["ranks"] if r["rank"] == 0)["handoff"]


def playback(p, stream):
    fps, frames, elapsed = p["video_fps"], p["num_frames"], p["total_seconds"]
    chunks = p["chunks"]
    events = handoff(p)["events"]
    if min(fps, frames, elapsed) <= 0:
        raise ValueError("Invalid duration")
    if stream and [e[2] for e in events] != sorted({c["segment"] for c in chunks}):
        raise ValueError("Missing streamed segment callback")
    if not stream and (len(events) != 1 or events[0][2] != -1):
        raise ValueError("Unexpected offline handoff")
    prev = sent = stalls = delay = 0
    releases, timeline = [], []
    for t, end, seg in events:
        if not (prev <= t <= elapsed + 0.001 and sent <= end <= frames):
            raise ValueError("Malformed handoff")
        add = end - sent
        wait = 0.0
        if add:
            releases.append(t)
            # First frame of this batch becomes due after the previous 'sent' frames.
            wait = max(0.0, t - (releases[0] + sent / fps + delay))
            delay += wait
            stalls += int(wait > 1e-6)
        timeline.append(
            dict(
                seg=seg + 1 if seg >= 0 else "整片",
                t=t,
                gap=t - prev,
                add=add,
                end=end,
                seconds=end / fps,
                stall=wait,
            )
        )
        prev, sent = t, end
    if sent != frames:
        raise ValueError("Incomplete stable frames")
    duration = frames / fps
    preview = next((t for t, n in handoff(p).get("previews", []) if n > 0), None)
    return dict(
        first=releases[0],
        preview=preview,
        total=elapsed,
        duration=duration,
        fps=frames / elapsed,
        target=fps,
        rtf=elapsed / duration,
        stall=delay,
        stalls=stalls,
        smooth=releases[0] + delay,
        worst_gap=max((b - a for a, b in zip(releases, releases[1:])), default=None),
        max_seg=max(e["gap"] for e in timeline) if stream else None,
        segments=len({c["segment"] for c in chunks}),
        batches=len(releases),
        peak=p["peak_allocated_gib"],
        frames=frames,
        text=sum(c["valid_text_tokens"] for c in chunks),
        video=sum(c["video_tokens"] for c in chunks),
        q=max(c["valid_q_tokens"] for c in chunks),
        kv=max(c["kv_slots"] for c in chunks),
    ), timeline


COUNTERS = {
    "ns": "gpu__time_duration.sum",
    "read": "dram__bytes_read.sum",
    "write": "dram__bytes_write.sum",
    "dram": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "tensor": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "fma": "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "fp32": "sm__pipe_fp32_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "alu": "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "tensor_instructions": "sm__inst_executed_pipe_tensor.sum",
    "fma_instructions": "sm__inst_executed_pipe_fma.sum",
    "alu_instructions": "sm__inst_executed_pipe_alu.sum",
    "l1": "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
    "l2": "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1_hits": "l1tex__t_sector_hit_rate.pct",
    "l2_hits": "lts__t_sector_hit_rate.pct",
    "occ": "sm__warps_active.avg.pct_of_peak_sustained_active",
}
PIPE_ALIASES = {
    key: metric.replace("sm__", "smsp__")
    for key, metric in COUNTERS.items()
    if key in ("tensor", "fma", "alu", "fp32")
}


def native_file(folder, kind):
    return folder / {"ncu": "kernels.ncu-rep", "nsys": "timeline.nsys-rep"}[kind]


def pressure(item):
    """Proxies for hardware activity, not fractions of wall time or causal diagnoses."""

    def strongest(names):
        pairs = [(item[k], k) for k in names if item[k] is not None]
        return max(pairs, default=(None, None))

    vec, vec_pipe = strongest(("fma", "fp32", "alu"))
    mem, mem_pipe = strongest(("dram", "l1", "l2"))
    scores = {"cube": item["tensor"], "vec": vec, "memory": mem}
    winner = None
    gap = None
    if item["dram"] is not None and all(v is not None for v in scores.values()):
        top, second, _ = sorted(scores, key=scores.get, reverse=True)
        gap = scores[top] - scores[second]
        if scores[top] >= 70 and gap >= 15:
            winner = top
    labels = {
        "cube": "Tensor 主导候选",
        "vec": "Vec-bound 候选",
        "memory": "访存主导候选",
    }
    return dict(
        cube_pct=item["tensor"],
        vec_pct=vec,
        vec_pipe=vec_pipe,
        memory_pct=mem,
        memory_pipe=mem_pipe,
        lead_pp=gap,
        hint=labels.get(winner, "证据不足" if gap is None else "混合或未饱和"),
        **{k + "_bound": None if winner is None else int(winner == k) for k in scores},
    )


def num(x):
    try:
        v = float(str(x).replace(",", ""))
        if math.isfinite(v):
            return v
    except ValueError:
        pass


def ncu_rows(folder):
    path = folder / "counters.csv"
    if not path.is_file():
        return []
    data, header = [], None
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as f:
        for line in csv.reader(f):
            if "Kernel Name" in line:
                header = line
                continue
            if not header or len(line) != len(header):
                continue
            raw = dict(zip(header, line))
            item = {k: num(raw.get(v)) for k, v in COUNTERS.items()}
            if not raw["Kernel Name"] or not any(x is not None for x in item.values()):
                continue
            for key, alternative in PIPE_ALIASES.items():
                source = COUNTERS[key]
                if item[key] is None:
                    item[key] = num(raw.get(alternative))
                    source = alternative
                item[key + "_metric"] = source if item[key] is not None else None
            total = None
            if item["read"] is not None and item["write"] is not None:
                total = item["read"] + item["write"]
            data.append(
                dict(
                    item,
                    kernel=raw["Kernel Name"],
                    launch_id=raw.get("ID"),
                    process_id=raw.get("Process ID"),
                    device=raw.get("Device"),
                    context=raw.get("Context"),
                    stream=raw.get("Stream"),
                    grid=raw.get("Grid Size"),
                    block=raw.get("Block Size"),
                    **pressure(item),
                    us=item["ns"] / 1000 if item["ns"] else None,
                    gbps=total / item["ns"] if item["ns"] and total is not None else None,
                )
            )
    return data


def fmt(x):
    if x is None or x == "":
        return "—"
    if isinstance(x, float):
        return f"{x:,.3f}" if abs(x) >= 0.001 or x == 0 else f"{x:.3g}"
    return escape(str(x))


def table(data, fields):
    if not data:
        return "<p>暂无可用记录。</p>"
    head = "".join(f"<th>{v}</th>" for k, v in fields)
    body = "".join("<tr>" + "".join(f"<td>{fmt(r.get(k))}</td>" for k, v in fields) + "</tr>" for r in data)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def curves(series, xmax, ymax, unit):
    colors = [
        "#007e76",
        "#d35c30",
        "#5653b0",
        "#a33865",
        "#1960a5",
        "#8e6900",
        "#47853a",
        "#72442e",
    ]
    svg = '<svg viewBox="0 0 760 196" role="img">'
    for i in range(5):
        y = 162 - i * 36
        svg += (
            f'<path d="M68 {y}H736" stroke="#dce5ed"/><text x="4" y="{y + 4}">{ymax * i / 4:.1f}{unit}</text>'
        )
        svg += f'<text text-anchor="middle" x="{68 + i * 167}" y="185">{xmax * i / 4:.2f}s</text>'
    legends = []
    for i, (label, points) in enumerate(series.items()):
        color = colors[i % len(colors)]
        xy = " ".join(f"{68 + 668 * x / xmax:.2f},{162 - 144 * y / ymax:.2f}" for x, y in points)
        svg += f'<polyline points="{xy}" fill="none" stroke="{color}" stroke-width="1.8"/>'
        if len(points) == 1:
            x, y = xy.split(",")
            svg += f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"/>'
        legends.append(f'<b style="color:{color}">● {escape(label)}</b>')
    return svg + "</svg><div>" + "　".join(legends) + "</div>"


def load_chart(folder, p):
    start, elapsed = handoff(p)["start"], p["total_seconds"]
    data = defaultdict(list)
    devices = read(folder / "command.json")["env"]["CUDA_VISIBLE_DEVICES"].split(",")
    for r in rows(folder / "gpu.csv"):
        t = float(r["clock"]) - start
        if 0 <= t <= elapsed and any(
            d.strip() == r["gpu"] or r["uuid"].startswith(d.strip()) for d in devices
        ):
            data[r["gpu"]].append(dict(r, t=t))
    if not data:
        return "<p>测速窗口内无 GPU 采样，检查 nvidia-smi 和 gpu_error.txt。</p>"
    summary, series = [], defaultdict(dict)
    for gpu, samples in sorted(data.items()):
        record = dict(gpu=gpu, samples=len(samples))
        for field in ("util", "mem_util", "mib", "watts", "mhz"):
            points = [(s["t"], num(s[field])) for s in samples if num(s[field]) is not None]
            if not points:
                continue
            values = [y for x, y in points]
            record[field] = max(values) / 1024 if field == "mib" else mean(values)
            if field in ("util", "mem_util"):
                series[field]["GPU " + gpu] = points
        summary.append(record)
    html = "<h3>测速窗口内的 GPU 负载</h3><p>按 nvidia-smi 设备号采样，包含同卡其他进程。显存活动率表示采样窗口中有读写的时间比例，不能等同于带宽利用率。</p>"
    for field, title in (("util", "GPU 活动率"), ("mem_util", "显存活动率")):
        if series[field]:
            html += f"<h4>{title} (%)</h4>" + curves(series[field], elapsed, 100, "%")
    return html + table(
        summary,
        [
            ("gpu", "设备"),
            ("samples", "采样数"),
            ("util", "GPU 均值 %"),
            ("mem_util", "显存活动均值 %"),
            ("mib", "设备显存峰值 GiB"),
            ("watts", "平均功率 W"),
            ("mhz", "SM 频率 MHz"),
        ],
    )


def linear_model(folder):
    work, skipped = [], set()
    for path in sorted((folder / "modules").glob("shapes.rank*.json")):
        payload = read(path)
        skipped.update(payload["skipped"])
        for row in payload["shapes"]:
            m, n, k, mode = (row[key] for key in ("m", "n", "k", "mode"))
            if not m:
                continue
            groups = (k + 127) // 128
            scales = 4 * groups * (n // 128 if mode == "FP8" else n) if mode != "float" else 0
            size = row["input_bytes"] * m * (k + n) + row["weight_bytes"] * k * n + scales
            if mode in ("W8A8", "FP8"):
                size += 2 * m * (k + 4 * groups)
            if mode == "W8A16":
                size += 4 * n * k
            ops = 2 * m * n * k
            work.append(
                dict(
                    row,
                    rank=int(path.stem.split("rank")[-1]),
                    ops=ops * row["calls"],
                    bytes=size * row["calls"],
                    intensity=ops / size,
                )
            )
    if not work:
        return "<p>未采集线性层形状。</p>"
    write_csv(folder / "linear_model.csv", work)
    aggregates = defaultdict(list)
    for row in work:
        aggregates[row["rank"], row["part"], row["mode"]].append(row)
    costs = []
    for (rank, part, mode), group in sorted(aggregates.items()):
        ops = sum(v["ops"] for v in group)
        size = sum(v["bytes"] for v in group)
        costs.append(
            dict(
                rank=rank,
                part=part,
                mode=mode,
                calls=sum(v["calls"] for v in group),
                tops=ops / 1e12,
                gb=size / 1e9,
                intensity=ops / size,
            )
        )
    html = "<h3>线性层计算与访存模型</h3><p>按 modules 局部形状估算。乘加按 2 次操作，计算量为 2MNK × 调用数。按层读一次输入、权重、系数，写一次同输入精度的输出，另计量化激活与系数读写或 BF16 还原权重读写。忽略缓存复用、重复访存、偏置及其他临时张量。仅含挂钩命中的线性层，不含 Attention 内积。逻辑流量与实际 DRAM 流量可不同。</p>"
    html += table(
        costs,
        [
            ("rank", "Rank"),
            ("part", "模块"),
            ("mode", "精度"),
            ("calls", "次数"),
            ("tops", "计算量 TOp"),
            ("gb", "逻辑流量 GB"),
            ("intensity", "强度 op/B"),
        ],
    )
    html += (
        "<details><summary>计算量最大的 20 个局部形状</summary>"
        + table(
            sorted(work, key=lambda x: -x["ops"])[:20],
            [(k, k) for k in ("rank", "part", "mode", "m", "n", "k", "calls")] + [("intensity", "op/B")],
        )
        + "</details>"
    )
    if skipped:
        html += "<p>启用编译，未采集形状的模块：" + fmt(sorted(skipped)) + "</p>"
    return html


def timeline_status(folder):
    """Use durable observations, including partial output from the previous launcher."""
    if not folder.is_dir():
        return ""
    markers = trace_progress(folder)
    counts = {
        stage: sum(v.startswith(stage + " ") for v in markers.values())
        for stage in ("released", "drained", "closing")
    }
    if any(folder.rglob("*.performance.json")):
        stage = "已写出推理指标，检查进程退出和 NSYS 报告生成"
    elif any(folder.rglob("*.metrics.rank*.json")):
        stage = "已通过采集后的分布式指标汇总"
    elif counts["released"] == 8:
        stage = "采集结束，八卡均已放行"
    elif counts["closing"]:
        stage = "八卡推理已结束，Rank 0 已进入关闭采集步骤"
    elif markers:
        stage = "已到达采集窗口，查看各卡最后标记"
    elif any(folder.glob("model_load.rank*.json")):
        stage = "已有模型加载记录，未找到采集进度标记"
    elif (folder / "launch.json").exists():
        stage = "已记录启动，缺少模型加载完成记录"
    else:
        stage = "没有可确认的启动记录"
    text = f"<p>{escape(folder.name)} · {stage}</p>"
    if markers:
        text += table(
            [{"rank": f"rank{i}", "marker": markers.get(f"rank{i}", "无记录")} for i in range(8)],
            [("rank", "进程"), ("marker", "最后标记及次数")],
        )
    return text


def profile(folder, ok):
    html = ""
    history = sorted(folder.glob("nsys.previous-*"))
    if "nsys" not in ok and (folder / "nsys").is_dir():
        html += "<h3>NSYS 未完成</h3>" + timeline_status(folder / "nsys")
    if history:
        html += (
            "<details><summary>上次 NSYS 留下的记录</summary>" + timeline_status(history[-1]) + "</details>"
        )
    stages = rows(folder / "modules/rank_stages.csv") if "modules" in ok else []
    comm = rows(folder / "operators/communication.csv") if "operators" in ok else []
    if stages:
        html += "<h3>模块耗时 · 八卡独占时间 (s)</h3><p>同一进程内扣除嵌套阶段。包含同步及测量开销，最大值可能来自不同卡。流式 VAE 若没有单独计时，不从其他模块推算。</p>"
        groups = defaultdict(dict)
        for r in stages:
            groups[r["stage"]][r["rank"]] = float(r["exclusive_s"])
        items = [
            dict(times, name=name, avg=mean(times.values()), peak=max(times.values()))
            for name, times in groups.items()
        ]
        html += table(
            sorted(items, key=lambda r: -r["peak"]),
            [("name", "阶段"), ("avg", "记录卡均值 s"), ("peak", "最大 s")]
            + [(str(i), f"R{i}") for i in range(8)],
        )
        html += linear_model(folder)
    if comm:
        html += "<h3>算子轮 · GPU 通信</h3><p>仅通信时间为 NCCL 未与其他 GPU 内核重叠的时间，包含等待。SP 发送量是逻辑值，不代表链路实测字节数。</p>"
        html += table(
            [
                dict(
                    {k: num(v) for k, v in r.items()},
                    gb=num(r["sp_all_to_all_send_bytes"]) / 1e9
                    if r.get("sp_all_to_all_send_bytes")
                    else None,
                )
                for r in comm
            ],
            [
                ("rank", "Rank"),
                ("kernel_union_ms", "内核并集 ms"),
                ("nccl_union_ms", "NCCL ms"),
                ("overlap_other_kernels_ms", "重叠 ms"),
                ("nccl_only_ms", "仅通信 ms"),
                ("nccl_pct_kernel_busy", "通信占忙碌 %"),
                ("gb", "SP 发送 GB"),
            ],
        )
    if stages or comm:
        mr = perf(folder / "modules")["ranks"] if stages else []
        html += "<h3>逐卡 Top 10</h3>"
        for i in range(8):
            m = next((r for r in mr if r["rank"] == i), {})
            c = next((r for r in comm if r["rank"] == str(i)), {})
            html += (
                f"<details><summary>Rank {i} · 模块、CUDA、CPU、通信与显存</summary>"
                + rank_top(folder, i, stages, c, m)
                + "</details>"
            )
    for kind in ("nsys", "ncu"):
        if kind not in ok:
            continue
        path = native_file(folder / kind, kind)
        if path.is_file() and path.stat().st_size:
            link = path.relative_to(folder.parent).as_posix()
            html += f'<p><a href="{escape(link)}" download>{escape(link)}</a> · {path.stat().st_size / 2**20:.2f} MiB</p>'
            if kind == "nsys":
                record = folder / kind / "command.json"
                if record.exists() and "--trace=nvtx" in read(record)["argv"]:
                    html += "<p>仅记录八进程的 NVTX 主机标记。没有 CUDA 内核或 OSRT 轨迹，标记区间不等同于 GPU 执行时间。</p>"
                elif record.exists() and "--trace=cuda,nvtx,osrt" in read(record)["argv"]:
                    html += "<p>复用旧版 CUDA、NVTX 和 OSRT 时间线。与新版采集开销不同，耗时对比请看 speed 轮。</p>"
                else:
                    html += "<p>八卡 CUDA 与 NVTX 时间线。按 seq_rank_0 到 seq_rank_7 对照内核和通信。时延取独立 speed 轮。</p>"
    if "ncu" in ok:
        data = ncu_rows(folder / "ncu")
        replay = folder / "ncu" / "replay.json"
        if replay.is_file():
            html += """<h3>Nsight Compute · 单卡独立线性算子</h3>
            <p>取 modules 轮 Rank 0 记录的矩阵形状，用合成输入和权重、无偏置复测。下表是计划重放的形状，实际命中的内核见计数器。
            未重放注意力、KV、通信或完整视频，不能据此推算八卡耗时或整体瓶颈。</p>"""
            html += table(
                read(replay)["shapes"],
                [
                    ("part", "模块"),
                    ("mode", "精度"),
                    ("m", "M"),
                    ("n", "N"),
                    ("k", "K"),
                    ("calls", "原始调用次数"),
                ],
            )
        else:
            html += "<h3>Nsight Compute · 旧版八卡推理 Rank 0 内核样本</h3>"
        html += """
        <p>Cube 取 Tensor 管线活动率，Vec 取可用 FMA、FP32、ALU 活动率最大值，访存取 DRAM、L1、L2 吞吐百分比最大值。三者不能相加。最高 ≥70% 且领先 ≥15 个百分点才标注候选方向。缺 Tensor、Vec 或 DRAM 时不推断。仅供定位，并非硬件直接测出的瓶颈。带宽按 DRAM 总字节除以内核时间计算。</p>"""
        html += table(
            data,
            [
                ("kernel", "内核"),
                ("hint", "线索"),
                ("cube_pct", "Cube %"),
                ("vec_pct", "Vec %"),
                ("vec_pipe", "Vec 来源"),
                ("memory_pct", "访存 %"),
                ("memory_pipe", "访存来源"),
                ("lead_pp", "领先百分点"),
                ("us", "μs"),
                ("read", "读 B"),
                ("write", "写 B"),
                ("gbps", "GB/s"),
                ("dram", "DRAM %"),
                ("sm", "SM %"),
                ("fma", "FMA %"),
                ("fp32", "FP32 %"),
                ("alu", "ALU %"),
                ("l1_hits", "L1 命中 %"),
                ("l2_hits", "L2 命中 %"),
                ("occ", "占用率 %"),
            ],
        )
    else:
        html += "<p>没有可用 NCU 计数器，无法仅凭 GPU 利用率判定访存、向量或 Tensor Core 瓶颈。</p>"
    return html


FIELDS = [
    ("first", "首批 s"),
    ("rtf", "RTF"),
    ("smooth", "无卡顿开播 s"),
    ("stall", "卡顿 s"),
    ("stalls", "卡顿次数"),
    ("preview", "首个预览 s"),
    ("launch_first", "进程启动至首批（含预热，如有）s"),
    ("load", "最慢加载 s"),
    ("max_seg", "最慢段 s"),
    ("worst_gap", "最长出帧间隔 s"),
    ("batches", "有效批次"),
    ("fps", "生成帧/s"),
    ("target", "播放帧/s"),
    ("total", "推理 s"),
    ("duration", "视频 s"),
    ("frames", "帧数"),
    ("segments", "段数"),
    ("peak", "峰值 GiB"),
    ("text", "文本 Token"),
    ("video", "视频 Token"),
    ("q", "最大有效 Q"),
    ("kv", "最大 KV 槽"),
]


def sample_html(folder, p, s, timeline):
    points = [(0, 0)]
    for e in timeline:
        points.extend([(e["t"], points[-1][1]), (e["t"], e["seconds"])])
    end = max(s["total"], s["smooth"] + s["duration"])
    points.append((end, s["duration"]))
    demand = [
        (0, 0),
        (s["first"], 0),
        (s["first"] + s["duration"], s["duration"]),
        (end, s["duration"]),
    ]
    html = "<h3>可播放内容与理想播放进度</h3><p>横轴为推理开始后的时间，纵轴为视频秒数。绿线低于橙线时，首批到达即开播将跟不上理想进度。</p>"
    html += curves(
        {"已交付的稳定内容": points, "首批起连续播放所需": demand},
        end,
        s["duration"],
        "s",
    )
    html += table(
        timeline,
        [
            ("seg", "段"),
            ("t", "到达 s"),
            ("gap", "距上次回调 s"),
            ("add", "新增帧"),
            ("end", "累计帧"),
            ("seconds", "累计视频 s"),
            ("stall", "本次卡顿 s"),
        ],
    )
    html += "<h3>序列长度与每块 AR 时间</h3><p>每行一个 Chunk。有效 Q 为视频和有效文本之和，槽位包含预留空间。AR 使用各卡 CUDA 事件，流式时可能含解码及等待，不能与模块耗时相加。</p>"
    chunks = []
    for i, c in enumerate(p["chunks"]):
        ar = [r["ar_chunk_ms"][i] for r in p["ranks"]]
        chunks.append(dict(c, seg=c["segment"] + 1, idx=i + 1, slow=max(ar), avg=mean(ar)))
    html += table(
        chunks,
        [
            ("seg", "段"),
            ("idx", "块"),
            ("segment_latents", "段 latent 帧"),
            ("chunk_latents", "块 latent 帧"),
            ("tokens_per_latent", "Token/latent"),
            ("video_tokens", "视频"),
            ("valid_text_tokens", "有效文本"),
            ("valid_q_tokens", "有效 Q"),
            ("q_slots", "Q 槽"),
            ("history_slots", "历史槽"),
            ("kv_slots", "KV 槽"),
            ("avg", "AR 均值 ms"),
            ("slow", "AR 最慢 ms"),
        ],
    )
    return html + load_chart(folder, p)


def verdict(s, budget, stream):
    if not stream:
        return "整片交付，不能边生成边播"
    issues = []
    if s["batches"] < 2:
        issues.append("没有持续出帧")
    if s["first"] > budget:
        issues.append("首批超时")
    if s["max_seg"] > budget and s["segments"] > 1:
        issues.append("段间隔超时")
    if s["rtf"] > 1:
        issues.append("平均吞吐不足")
    if s["stalls"]:
        issues.append("播放会卡顿")
    return "、".join(issues) or "本样本满足生成侧目标"


STYLE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>BenchSeq 实时交付分析</title>
<style>
body{background:#eff3f6;color:#163044;margin:3vw auto;width:94%;max-width:1540px;font:15px/1.65 system-ui,sans-serif}
section{background:white;border:1px solid #d9e3ea;border-radius:14px;padding:1.4em;margin:18px 0}
header{background:#123149;color:white;border-radius:14px;padding:1.6em}
h1,h2,h3{line-height:1.3;margin:10px 0}h3{margin-top:24px}p{overflow-wrap:anywhere}
.scroll{overflow:auto;max-height:60vh}table{width:100%;border-spacing:0;white-space:nowrap;font:14px/1.5 system-ui;font-variant-numeric:tabular-nums}
td,th{padding:9px;text-align:right;border-bottom:1px solid #e1e8eb}th{position:sticky;top:0;background:#183b52;color:white;z-index:2}
td:first-child,th:first-child{position:sticky;left:0;text-align:left;min-width:100px;max-width:300px;overflow-wrap:anywhere;white-space:normal}
td:first-child{background:#f1f7fa}th:first-child{z-index:3}tr:hover{background:#ecfaf6}
summary,a{cursor:pointer;color:#00665e;font-weight:600}summary{padding:10px 0}
pre{overflow:auto}svg{width:100%;max-width:1000px;font:12px system-ui;display:block;fill:#435c6b}
.bar{background:linear-gradient(to right,#cdeee9 var(--bar),transparent var(--bar));white-space:normal;overflow-wrap:anywhere;min-width:200px}
.warn{color:#9a3a12}.ok{color:#007667}a{display:inline-block;margin-right:15px}small{letter-spacing:2px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:12px;margin:16px 0}
article{padding:14px;border-radius:10px;background:#f0f6f7;border-left:4px solid #237b82}
article div{display:flex;gap:18px;margin:9px 0}article strong{display:block;font-size:19px}
@media(max-width:650px){section,header{padding:12px}h1{font-size:23px}h2{font-size:19px}td:first-child,th:first-child{max-width:125px}td,th{padding:6px}}
</style><body id="top">"""


def render(root):
    meta = read(root / "latency.json")
    active = meta.get("active_phases", meta["phases"])
    budget = meta["budget"]
    samples, statuses, sections, overview = [], [], [], []
    hardware = []
    for case in meta["cases"]:
        name = case["name"]
        folder = root / name
        ok = []
        html = f'<section id="{name}"><a href="#top">↑ 总览</a><h2>{name} · {case["sequence"]}</h2>'
        html += f"<p>DiT {case['compute']} · KV {case['kv']} · {'Sparse' if case['sparse'] else 'Dense'} · VAE {case['vae']} · SP8/TP1 · recent 18</p>"
        results = []
        for phase in meta["phases"]:
            path = folder / phase
            status = path / "status.json"
            state = read(status) if status.is_file() else {}
            message = state.get("error", "等待 / 中断")
            if state.get("ok"):
                try:
                    if phase in ("ncu", "nsys"):
                        native = native_file(path, phase)
                        if phase == "ncu":
                            data = ncu_rows(path)
                            if not data:
                                raise ValueError("没有可读的 NCU 计数器")
                            scope = (
                                "single_gpu_synthetic" if (path / "replay.json").is_file() else "legacy_8gpu"
                            )
                            hardware.extend(dict(case=name, rank=0, scope=scope, **row) for row in data)
                        if not native.is_file() or not native.stat().st_size:
                            if phase == "ncu":
                                ok.append(phase)  # legacy CSV-only pass remains readable
                            raise ValueError(f"缺少 {native.name}，可续跑补采")
                    if phase.startswith("speed"):
                        p = perf(path)
                        s, timeline = playback(p, case["stream"])
                        if (path / "launch.json").is_file():
                            s["launch_first"] = (
                                handoff(p)["start"] - read(path / "launch.json")["start"] + s["first"]
                            )
                        loads = [read(f)["total_seconds"] for f in path.glob("model_load.rank*.json")]
                        if len(loads) == 8:
                            s["load"] = max(loads)
                        result = dict(
                            s,
                            name=name,
                            trial=phase,
                            verdict=verdict(s, budget, case["stream"]),
                        )
                        results.append((result, path, p, timeline))
                        samples.append(result)
                        write_csv(path / "delivery.csv", timeline)
                    ok.append(phase)
                    message = "ok"
                except (
                    ValueError,
                    OSError,
                    KeyError,
                    IndexError,
                    StopIteration,
                ) as exc:
                    message = f"数据缺损 {exc}"
            if phase not in active and not state:
                message = "本次未安排"
            statuses.append(dict(name=name, phase=phase, scheduled=phase in active, state=message))
        if results:
            middle = median(x[0]["total"] for x in results)
            s, path, p, timeline = min(results, key=lambda x: abs(x[0]["total"] - middle))
            count = sum(x[0]["verdict"] == "本样本满足生成侧目标" for x in results)
            overview.append(dict(s, passed=f"{count}/{len(results)}" if case["stream"] else "—"))
            html += f"<p>{p['height']}×{p['width']} · Seed {p['seed']} · 去噪 {p['steps']} 步 · 图表选 {s['trial']}。{s['verdict']}。</p>"
            html += table(
                [x[0] for x in results],
                [("trial", "样本"), ("verdict", "判断")] + FIELDS,
            )
            if s["rtf"] > 1:
                html += f'<p class="warn">保持帧数不变，至少还需压缩 {s["total"] - s["duration"]:.3f} s 才能追平播放速度。</p>'
            if s["stall"] > 1e-6:
                html += f'<p class="warn">首批到达后额外缓存 {s["stall"]:.3f} s 可覆盖这条轨迹的供给缺口。该值使用整段结果回算，不能保证下次运行。</p>'
            html += sample_html(path, p, s, timeline)
        else:
            html += "<p>没有完整测速数据，参见轮次状态和 run.log。</p>"
        try:
            html += profile(folder, ok)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            html += f'<p class="warn">分析数据缺损 {fmt(exc)}</p>'
            statuses.append(dict(name=name, phase="report", state=str(exc)))
        sections.append(html + "</section>")
    scheduled = [r for r in statuses if r.get("scheduled", True)]
    completed = sum(r["state"] == "ok" for r in scheduled)
    html = (
        STYLE
        + f"""<header><small>BENCHSEQ　/　LATENCY</small><h1>视频交付与实时交互</h1>
    <div>本次计划 {completed} / {len(scheduled)} 轮已完成 · {"有预热" if meta["warmup"] else "无预热"} · 首批和每段预算 {budget:g} s</div></header>
    <section><h2>生成侧可行性</h2><p>"""
    )
    html += "".join(f'<a href="#{c["name"]}">{c["name"]}</a>' for c in meta["cases"]) + "</p>"
    if (root / "last_stop.json").exists():
        stop = read(root / "last_stop.json")
        html += f'<p class="warn">最近一次停止记录（历史） {fmt(stop["utc"])} · {fmt(stop["case"])} / {fmt(stop["phase"])} · {fmt(stop["error"])}</p>'
    html += '<div class="cards">'
    for row in overview:
        label = "流式" if row["name"].endswith("-stream") else "整片"
        html += f'<article><a href="#{row["name"]}">#{row["name"].split("-")[1]} · {label}</a><div>'
        for key, unit in (("first", "首批 s"), ("rtf", "RTF"), ("stall", "卡顿 s")):
            html += f"<span>{unit}<strong>{row[key]:.3f}</strong></span>"
        html += f"</div>{row['verdict']}</article>"
    html += "</div><details><summary>展开横向对照表 · 时间、吞吐、显存和序列长度</summary>"
    html += (
        table(
            overview,
            [
                ("name", "Case / 模式"),
                ("verdict", "代表样本判断"),
                ("passed", "达标/成功测速"),
            ]
            + FIELDS,
        )
        + "</details>"
    )
    html += """<p>首批从模型开始处理本次输入算到 Rank 0 拿到首批稳定 uint8 画面。首个预览则是 CPU 回调第一次收到非空画面，可能含以后会被替换的尾帧。整片模式需等整片。RTF = 最慢进程测速秒数 ÷ 视频时长，≤ 1 表示平均吞吐够用。无卡顿开播指回看本次轨迹时，最早可以连续播放的起始时刻。</p>
    <p>流式达标要求至少两次有效交付，首批和每个段的回调间隔都不超过预算，RTF ≤ 1 且首批即播无卡顿。整片播放不卡顿不代表能实时交互。预算以段为单位，段本身未必是 1 秒视频。没有测量临时改变指令后的响应、排队、模型加载、编码、网络或客户端显示。</p>
    <p>各配置选择总耗时最接近中位数的一次成功测速，并列取先到者。每轮完整数据在 summary.csv。一次成功不能证明长期稳定，失败和待运行轮次见下表。</p>"""
    for c in meta["cases"]:
        if not c["stream"]:
            continue
        a = next((r for r in overview if r["name"] == f"case-{c['id']}-offline"), None)
        b = next((r for r in overview if r["name"] == c["name"]), None)
        if a and b:
            html += f"<p><b>#{c['id']} 流式相对整片</b>　首批提前 {a['first'] - b['first']:.3f} s，连续开播提前 {a['smooth'] - b['smooth']:.3f} s，总耗时变化 {b['total'] - a['total']:+.3f} s，峰值显存变化 {b['peak'] - a['peak']:+.2f} GiB。提前量为负表示更晚。</p>"
    html += (
        "<details open><summary>轮次与失败信息</summary>"
        + table(
            statuses,
            [
                ("name", "配置"),
                ("phase", "轮次"),
                ("scheduled", "本次计划"),
                ("state", "状态 / 错误"),
            ],
        )
        + "</details></section>"
    )
    html += "".join(sections) + "</body></html>"
    write_csv(root / "status.csv", statuses)
    write_csv(root / "summary.csv", samples)
    if "ncu" in meta["phases"]:
        write_csv(root / "kernel_pressure.csv", hardware)
    tmp = root / "index.tmp"
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(root / "index.html")
    print(root / "index.html", flush=True)
    return completed == len(scheduled)
