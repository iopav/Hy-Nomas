"""Read GPU kernel events from BenchINT8 Chrome traces without loading PyTorch."""
from collections import Counter
import gzip
import hashlib
import json
import math
import os
import re
from statistics import mean
import zlib


KERNELS = {
    "quantize128": "_quantize128",
    "gemm128": "_gemm128",
    "vae_fp8_quantize": "_vae_fp8_quantize",
    "vae_fp8_gemm": "_vae_fp8_gemm",
    "kv_quant": "_quantize_rows",
    "kv_dequant": "_dequantize_rows",
    "flex": "flex_attention",
}
LINEARS = (("dit128", "quantize128", "gemm128"), ("vae_fp8", "vae_fp8_quantize", "vae_fp8_gemm"))
CACHE_VERSION = 2
EVENTS = re.compile(r'"traceEvents"\s*:\s*\[')
SEPARATOR = re.compile(r'[\s,]*')


def events(path):
    """Advance a cursor within each chunk rather than copying a whole trace per event."""
    decoder = json.JSONDecoder()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        data = ""
        while not (match := EVENTS.search(data)):
            chunk = stream.read(131072)
            if not chunk:
                raise ValueError("missing traceEvents")
            data = data[-128:] + chunk
        pos = match.end()
        while True:
            pos = SEPARATOR.match(data, pos).end()
            if data.startswith("]", pos):
                # Drain the footer so gzip can validate its checksum.
                while stream.read(131072):
                    pass
                return
            try:
                event, pos = decoder.raw_decode(data, pos)
            except json.JSONDecodeError:
                # Grow geometrically for large events instead of repeatedly
                # decoding the same prefix once per 128 KiB.
                chunk = stream.read(max(131072, len(data) - pos))
                if not chunk or len(data) - pos > 64 * 1024**2:
                    raise ValueError("invalid or truncated trace event")
                data, pos = data[pos:] + chunk, 0
                continue
            if not isinstance(event, dict):
                raise ValueError("invalid trace event")
            yield event


def linear_metrics(result, prefix=""):
    for group, quant, gemm in LINEARS:
        q = result[prefix + quant + "_ms"]
        total = q + result[prefix + gemm + "_ms"]
        result[prefix + group + "_total_ms"] = total
        if total:
            result[quant + "_pct"] = 100 * q / total


def summarize_trace(path):
    calls, elapsed = Counter(), Counter()
    seen = False
    for event in events(path):
        if event.get("cat") != "kernel" or event.get("ph") != "X":
            continue
        duration = float(event["dur"])
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("invalid kernel duration")
        seen = True
        name = event["name"].lower()
        for key, needle in KERNELS.items():
            if needle in name or (key == "flex" and "flex_attn" in name):
                elapsed[key] += duration
                calls[key] += 1
                break
    if not seen:
        raise ValueError("no GPU kernels")
    result = {}
    for key in KERNELS:
        result[key + "_calls"] = calls[key]
        result[key + "_ms"] = elapsed[key] / 1000
        if calls[key]:
            result[key + "_avg_us"] = elapsed[key] / calls[key]
    linear_metrics(result)
    return result


def cached_trace(path, cache_dir, label):
    stat = path.stat()
    stamp = [CACHE_VERSION, stat.st_size, stat.st_mtime_ns, stat.st_ino]
    key = hashlib.sha256(str(path).encode()).hexdigest()
    cache = cache_dir / (key + ".json")
    try:
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved["stamp"] == stamp and isinstance(saved["metrics"], dict):
            print(f"{label} cached", flush=True)
            return saved["metrics"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    print(f"{label} reading {stat.st_size / 2**20:.1f} MiB compressed", flush=True)
    metrics = summarize_trace(path)
    current = path.stat()
    if stamp != [CACHE_VERSION, current.st_size, current.st_mtime_ns, current.st_ino]:
        raise ValueError("Trace changed while reading")
    try:
        cache_dir.mkdir(exist_ok=True, parents=True)
        tmp = cache.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(dict(stamp=stamp, metrics=metrics)), encoding="utf-8")
        tmp.replace(cache)
    except OSError as exc:
        print(f"Cannot cache {label}: {exc}", flush=True)
    return metrics


def case_kernels(root, row):
    ranks = []
    for rank in range(row["sp"] * row["tp"]):
        path = root / row["case"] / "operators" / f"sample.rank{rank}.chrome_trace.json.gz"
        item = {k: row[k] for k in ("id", "case", "resolution", "compute", "vae_format", "operators")}
        item.update(rank=rank, status="无 Trace")
        if path.is_file():
            try:
                item.update(cached_trace(path, root / "report" / ".trace-cache",
                                         f"Case {row['id']} Rank {rank}"))
                item["status"] = "ok"
            except (OSError, EOFError, ValueError, TypeError, KeyError, AttributeError, zlib.error) as exc:
                item["status"] = f"Trace 无效 ({exc})"
        ranks.append(item)
    good = [r for r in ranks if r["status"] == "ok"]
    row["trace_ranks"] = len(good)
    if good:
        for key in KERNELS:
            row["mean_" + key + "_ms"] = mean(r[key + "_ms"] for r in good)
            count = sum(r[key + "_calls"] for r in good)
            row["sum_" + key + "_calls"] = count
            row["pooled_" + key + "_avg_us"] = (
                1000 * sum(r[key + "_ms"] for r in good) / count if count else None
            )
        linear_metrics(row, "mean_")
        for group, quant, gemm in LINEARS:
            row[group + "_ranks"] = sum(bool(r[quant + "_calls"] and r[gemm + "_calls"]) for r in good)
            expected = row["compute"] != "none" if group == "dit128" else row["vae_format"] == "triton-fp8"
            if expected and not row[group + "_ranks"]:
                row["notes"] = (row.get("notes", "") + f" | {group} 未匹配到量化和 GEMM，请检查 Trace").strip(" |")
    return ranks
