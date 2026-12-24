"""Serial 2x2x2 offline Hy-Nomas benchmark. Run from the repository root."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import itertools
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def union_us(intervals):
    end, total = float("-inf"), 0
    for a, b in sorted(intervals):
        total += max(0, b - max(a, end))
        end = max(b, end)
    return total


def communication(events, rank):
    nccl, other = [], []
    kernels, cpu = Counter(), Counter()
    for e in events:
        if e.get("ph") != "X" or "dur" not in e:
            continue
        name = e.get("name", "")
        if e.get("cat") == "kernel":
            span = (e["ts"], e["ts"] + e["dur"])
            if "nccl" in name.lower():
                nccl.append(span)
                kernels[name] += e["dur"]
            else:
                other.append(span)
        elif name.startswith("c10d::"):
            cpu[name] += 1
    if not nccl and not other:
        raise ValueError(f"rank {rank}: no GPU kernels in trace, check CUPTI")
    comm, compute, busy = union_us(nccl), union_us(other), union_us(nccl + other)
    overlap = max(0, comm + compute - busy)
    return dict(rank=rank, kernel_union_ms=busy/1000, nccl_kernel_count=len(nccl),
                nccl_union_ms=comm/1000 if nccl else None,
                overlap_other_kernels_ms=overlap/1000 if nccl else None,
                nccl_only_ms=(comm-overlap)/1000 if nccl else None,
                nccl_pct_kernel_busy=100*comm/busy if nccl and busy else None,
                c10d_calls=json.dumps(cpu), nccl_kernel_sum_us=json.dumps(kernels))


def collect(path, phase, rollout, sparse, world):
    files = list(path.rglob("*.performance.json"))
    if len(files) != 1:
        raise ValueError(f"Expected one performance file, found {len(files)}")
    p = json.loads(files[0].read_text(encoding="utf-8"))
    chunks = p["chunks"]
    if not chunks or p["rollout"] != rollout or sorted(r["rank"] for r in p["ranks"]) != list(range(world)):
        raise ValueError("Missing chunks, incorrect rollout or missing ranks")
    if any(bool(r["sparse_calls"]) != sparse for r in p["ranks"]):
        raise ValueError("Sparse execution counters disagree with requested mode")
    if phase == "speed":
        for i, chunk in enumerate(chunks):
            for r in p["ranks"]:
                chunk[f"rank{r['rank']}_ar_ms"] = r["ar_chunk_ms"][i]
    segments = {}
    for c in chunks:
        s = c["segment"]
        row = segments.setdefault(s, dict(segment=s, latents=c["segment_latents"],
                                         chunks=0, video_tokens=0))
        row["chunks"] += 1
        row["video_tokens"] += c["video_tokens"]
        if phase == "speed":
            for r in p["ranks"]:
                field = f"rank{r['rank']}_ar_ms"
                row[field] = row.get(field, 0) + c[field]
        bounds = p["input_boundaries"]
        if bounds and bounds[-1] == p["num_frames"]:
            row["input_frames"] = bounds[s+1] - bounds[s]
    write_csv(path / "chunks.csv", chunks)
    write_csv(path / "segments.csv", list(segments.values()))
    if phase == "modules":
        from scripts.inference.summarize_rank_timings import summarize
        summarize(path, world)
    if phase == "operators":
        from hymm.utils.session_metrics import trace_events
        rows = [communication(trace_events(path / f"sample.rank{r}.chrome_trace.json.gz"), r)
                for r in range(world)]
        for r, row in enumerate(rows):
            row.update(json.loads((path / f"traffic.rank{r}.json").read_text()))
        write_csv(path / "communication.csv", rows)
        if world > 1 and any(not row["nccl_kernel_count"] for row in rows):
            raise ValueError("No NCCL kernels detected on one or more ranks; inspect communication.csv")
    result = dict(actual_hw=f"{p['height']}x{p['width']}", frames=p["num_frames"],
                  steps=p["steps"], seed=p["seed"], prompt_sha256=p["prompt_sha256"],
                  segments=len(segments), chunks=len(chunks),
                  segment_latents=json.dumps([s["latents"] for s in segments.values()]),
                  chunk_latents=json.dumps([c["chunk_latents"] for c in chunks]),
                  tokens_per_latent=chunks[0]["tokens_per_latent"],
                  max_q_slots=max(c["q_slots"] for c in chunks),
                  max_kv_slots=max(c["kv_slots"] for c in chunks),
                  peak_allocated_gib=p["peak_allocated_gib"], seconds=p["total_seconds"],
                  playback_fps=p["video_fps"])
    if phase == "speed":
        result.update(generated_fps=p["generated_fps"], realtime_ratio=p["generated_fps"]/p["video_fps"],
                      realtime=p["generated_fps"] >= p["video_fps"])
    if rollout == "chunk_ar" and len(chunks) == len(segments):
        result["warning"] = "No segment split; reduce --chunk-size"
    return result


def plan(args, root):
    for (h, w), rollout, sparse in itertools.product(
            [(720, 1280), (480, 832)], ["seg_ar", "chunk_ar"], [False, True]):
        label = f"{h}x{w}_{rollout}_{'sparse' if sparse else 'dense'}"
        for phase in args.passes:
            path = root / label / phase
            if sparse and rollout == "chunk_ar":
                yield label, phase, path, rollout, sparse, None
                continue
            options = {
                "inference.video_size": f"[{h},{w}]", "inference.rollout_type": rollout,
                "inference.inference_chunk_size": args.chunk_size if rollout == "chunk_ar" else 0,
                "inference.pad_segment_to_chunk_size": False,
                "inference.seg_ar_segment_vae_decode": False,
                "inference.sparse_attention.enabled": sparse,
                "inference.sparse_attention.router_mode": "triton_bf16",
                "inference.sparse_attention.flex_sparse_layout": "compact",
                "inference.sparse_attention.memory_efficient": True,
                "inference.sparse_optim.enabled": False, "inference.sliding_window.enabled": False,
                "model.dit.seg_ar_attention_backend": "flex",
                "inference.max_iters": 1, "inference.skip_existing": False,
                "inference.profile_memory": phase == "modules", "inference.save_latents": False,
                "inference.save_path": path, "inference.seed": args.seed,
            }
            for arg in args.overrides:
                if "=" not in arg or arg.lstrip("+").split("=")[0] in (
                        *options, "parallelism.sp_size", "parallelism.tp_size"):
                    raise ValueError(f"Use common Hydra key=value overrides only, conflicting option {arg}")
            cmd = ["bash", "scripts/inference/inference_from_config.sh", args.config,
                   "--sp-size", str(args.gpus), "--tp-size", "1", *args.overrides]
            cmd += [f"{k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in options.items()]
            yield label, phase, path, rollout, sparse, cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment/inference_5090.yaml")
    parser.add_argument("--output", type=Path, default=Path("output") / datetime.now().strftime("grid_%Y%m%d_%H%M%S"))
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=5, help="latent frames")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--passes", nargs="+", choices=["speed", "modules", "operators"],
                        default=["speed", "modules", "operators"])
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    if args.chunk_size < 1 or args.gpus < 1 or len(set(args.passes)) != len(args.passes):
        parser.error("Positive chunk-size and GPU count, distinct passes required")
    root = args.output
    jobs = list(plan(args, root))
    if args.dry_run:
        for label, phase, _, _, _, cmd in jobs:
            if cmd is None:
                print(f"# UNSUPPORTED {label} {phase}")
                continue
            print(f"HY_GRID_PASS={phase} HY_GRID_WARMUP={int(not args.no_warmup)} {shlex.join(cmd)}")
        return 0
    if not Path(args.config).is_file():
        parser.error("Use --config configs/experiment/<your working 5090 preset>.yaml")
    env = os.environ.copy()
    env.pop("HY_PROFILE_DIR", None)
    env.pop("HY_INFER_SAVE_FINAL_LATENTS_PATH", None)
    env.setdefault("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(args.gpus))))
    if len(env["CUDA_VISIBLE_DEVICES"].split(",")) != args.gpus:
        parser.error("CUDA_VISIBLE_DEVICES must match --gpus")
    env.setdefault("NCCL_SOCKET_IFNAME", "lo")
    env.setdefault("NCCL_IB_DISABLE", "1")
    env["HY_GRID_WARMUP"] = str(int(not args.no_warmup))
    root.mkdir(parents=True, exist_ok=False)
    (root / "preset.yaml").write_bytes(Path(args.config).read_bytes())
    from wait8 import monitored
    results, reference = {}, None
    for i, (label, phase, path, rollout, sparse, cmd) in monitored(jobs, results, grid5090=True):
        if (label, phase) in results and path.exists():
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                parser.error(f"Unsafe retry directory: {path}")
            path.rename(path.with_name(phase + datetime.now().strftime(".previous_%Y%m%d_%H%M%S_%f")))
        path.mkdir(parents=True)
        print(f"[{i}/{len(jobs)}] {path}", flush=True)
        if cmd is None:
            results[label, phase] = dict(case=label, phase=phase, status="UNSUPPORTED", folder=str(path),
                                         reason="Native sparse attention requires cache_txt=True")
            write_csv(root / "summary.csv", results.values())
            if phase == "speed":
                write_csv(root / "fps.csv", [r for r in results.values() if r["phase"] == "speed"])
            continue
        env["HY_GRID_PASS"] = phase
        settings = {k: env[k] for k in ("CUDA_VISIBLE_DEVICES", "HY_GRID_WARMUP", "HY_GRID_PASS",
                                        "NCCL_SOCKET_IFNAME", "NCCL_IB_DISABLE")}
        (path / "command.json").write_text(json.dumps(dict(env=settings, argv=cmd), indent=2))
        row = dict(case=label, phase=phase, status="ok", folder=str(path))
        try:
            with (path / "run.log").open("w") as log:
                subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            info = collect(path, phase, rollout, sparse, args.gpus)
            signature = tuple(info[k] for k in ("prompt_sha256", "seed", "steps", "frames",
                                                 "playback_fps", "segment_latents"))
            if reference is not None and reference != signature:
                raise ValueError("Prompt, seed, steps, frame count, fps or segment schedule changed")
            reference = signature
            row.update(info)
            if "warning" in info:
                print(info["warning"], flush=True)
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
            row.update(status="failed", error=str(exc))
            print(f"FAILED {path}: {exc}", file=sys.stderr)
        results[label, phase] = row
        write_csv(root / "summary.csv", results.values())
        speeds = [r for r in results.values() if r["phase"] == "speed"]
        if speeds:
            write_csv(root / "fps.csv", speeds)
    print(root / "summary.csv")
    return int(any(row["status"] == "failed" for row in results.values()))


if __name__ == "__main__":
    sys.exit(main())
