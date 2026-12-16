"""Exclusive wall-time accounting and native profiler for sequential requests."""
from collections import defaultdict
from contextlib import contextmanager, nullcontext
import csv
import json
from pathlib import Path
import time

import torch


class TurnRecorder:
    def __init__(self, mode, device, *, clock=time.perf_counter, synchronize=None):
        self.mode, self.device, self.clock = mode, device, clock
        self.sync = synchronize or (lambda: torch.cuda.synchronize(device))
        self.rows, self.stack = [], []

    @contextmanager
    def stage(self, name):
        if self.mode == "off":
            yield
            return
        if self.mode == "timeline":
            with torch.profiler.record_function(name):
                yield
            return
        marker = torch.profiler.record_function(name) if self.mode == "profile" else nullcontext()
        with marker:
            self.sync()
            began = self.clock()
            row = dict(stage=name, depth=len(self.stack), children_seconds=0.0, error=None)
            self.stack.append(row)
            try:
                yield
            except BaseException as exc:
                row["error"] = type(exc).__name__
                raise
            finally:
                self.sync()
                row["inclusive_seconds"] = self.clock() - began
                row["exclusive_seconds"] = max(0.0, row["inclusive_seconds"] - row["children_seconds"])
                self.stack.pop()
                if self.stack:
                    self.stack[-1]["children_seconds"] += row["inclusive_seconds"]
                self.rows.append(row)

    def totals(self, wall):
        values = defaultdict(float)
        for row in self.rows:
            values[row["stage"]] += row["exclusive_seconds"]
        if self.mode not in ("off", "timeline"):
            values["unattributed_and_instrumentation"] = max(0.0, wall - sum(values.values()))
        return dict(values)


def grouped_wait(values):
    groups = defaultdict(float)
    for name, seconds in values.items():
        if name.lower().endswith(("_h2d", "_d2h")):
            key = "model_and_kv_transfers"
        elif name in ("text_encode", "qwen_text_encoding"):
            key = "qwen"
        elif name in ("vae_total", "vae_decode", "postprocess"):
            key = "vae"
        elif name in ("denoise", "cache_write", "cache_attention", "int8_encode",
                      "int8_decode", "kv_rebuild", "kv_gpu_pack", "kv_cpu_pack"):
            key = "dit_and_cache_except_flex"
        else:
            key = name
        groups[key] += seconds
    return dict(sorted(groups.items(), key=lambda pair: -pair[1]))


def trace_events(path):
    """Stream the traceEvents array so a large trace need not fit in RAM."""
    import gzip
    decoder = json.JSONDecoder()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        data = ""
        while '"traceEvents"' not in data:
            block = stream.read(65536)
            if not block:
                raise ValueError("Missing traceEvents")
            data += block
        data = data.split('"traceEvents"', 1)[1]
        while "[" not in data:
            block = stream.read(65536)
            if not block:
                raise ValueError("Missing trace array")
            data += block
        data = data.split("[", 1)[1]
        while True:
            data = data.lstrip(" \t\r\n,")
            if data.startswith("]"):
                return
            try:
                event, end = decoder.raw_decode(data)
            except json.JSONDecodeError:
                block = stream.read(65536)
                if not block:
                    raise
                data += block
                continue
            yield event
            data = data[end:]


def timeline_summary(events):
    """Correlate CPU launch calls with device starts. Times in trace are microseconds."""
    launches, intervals, delays, kernels = {}, defaultdict(list), [], []
    for event in events:
        if event.get("ph") != "X" or "dur" not in event:
            continue
        category = event.get("cat")
        corr = event.get("args", {}).get("correlation")
        start = event["ts"]
        end = start + event["dur"]
        if category == "cuda_runtime" and corr is not None and "LaunchKernel" in event["name"]:
            launches[corr] = end
        if category in ("kernel", "gpu_memcpy", "gpu_memset"):
            intervals[category].append((start, end))
            intervals["device_activity"].append((start, end))
            if category == "kernel":
                kernels.append((corr, start))
        if category == "cuda_runtime" and "Synchronize" in event["name"]:
            intervals["host_sync"].append((start, end))
    for corr, start in kernels:
        if corr in launches:
            delays.append(max(0, start - launches[corr]))
    def union_ms(spans):
        stop = float("-inf")
        total = 0
        for a, b in sorted(spans):
            total += max(0, b - max(stop, a))
            stop = max(stop, b)
        return total / 1000
    delays.sort()
    return dict(activity_union_ms={k: union_ms(v) for k, v in intervals.items()},
                matched_launches=len(delays),
                launch_return_to_kernel_start_p50_us=delays[(len(delays)-1)//2] if delays else None,
                launch_return_to_kernel_start_p95_us=delays[(95*len(delays)-1)//100] if delays else None,
                note="Intervals overlap. Launch lag includes dependencies and backlog; it is not additive queue time.")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_report(directory, report):
    directory = Path(directory)
    write_json(directory / "report.json", report)
    fields = ["turn", "status", "requested_seconds", "output_frames", "wall_seconds",
              "profiler_export_seconds", "peak_allocated_bytes", "peak_reserved_bytes",
              "largest_stage", "largest_stage_percent"]
    with (directory / "turns.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["turns"])
    lines = ["# Sequential session timing", "",
             f"Mode: {report['mode']}. Status: {report['status']}.", "",
             "Wall time includes input preparation through closed video file; excludes trace export.",
             "Stage values are exclusive synchronized wall times, not GPU kernel sums.",
             "Off mode has no stage attribution. First-turn compilation is not steady-state latency.",
             "Unattributed time includes bookkeeping, uninstrumented work and synchronization overhead.", "",
             "| Turn | Status | Wall (s) | Largest stage | Share |", "|---|---|---:|---|---:|"]
    for row in report["turns"]:
        lines.append(f"| {row['turn']} | {row['status']} | {row.get('wall_seconds', 0):.3f} | "
                     f"{row.get('largest_stage', 'unavailable')} | {row.get('largest_stage_percent', 0):.1f}% |")
        for name, seconds in row.get("group_seconds", {}).items():
            lines.append(f"| {row['turn']} | {name} | {seconds:.4f} | | {100*seconds/row['wall_seconds']:.2f}% |")
    for row in report["turns"]:
        if "timeline" in row:
            lines.extend(["", f"Turn {row['turn']} CUDA observations (overlapping intervals)", "",
                          json.dumps(row["timeline"])])
    if report.get("error"):
        lines.extend(["", report["error"]])
    (directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_profile(profiler, directory, turn):
    stem = Path(directory) / f"turn{turn:03d}"
    _export_tables(profiler, stem)


@contextmanager
def profile_rank(directory, rank, device):
    """One whole measured sample per rank, without synchronous stage timers."""
    from hymm.utils.inference_metrics import observe_stages
    from hymm.distributed.communications import _sp_traffic
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    traffic = dict(sp_all_to_all_calls=0, sp_all_to_all_send_bytes=0)
    token = _sp_traffic.set(traffic)
    try:
        with torch.profiler.profile(activities=activities) as profiler, observe_stages(TurnRecorder("timeline", device)):
            yield
    finally:
        _sp_traffic.reset(token)
    write_json(directory / f"traffic.rank{rank}.json", traffic)
    _export_tables(profiler, directory / f"sample.rank{rank}")


def _export_tables(profiler, stem):
    profiler.export_chrome_trace(str(stem) + ".chrome_trace.json.gz")
    averages = profiler.key_averages()
    for label, key in (("cpu_self", "self_cpu_time_total"), ("cuda_self", "self_device_time_total")):
        Path(str(stem) + f".{label}.txt").write_text(
            averages.table(sort_by=key, row_limit=100), encoding="utf-8")
