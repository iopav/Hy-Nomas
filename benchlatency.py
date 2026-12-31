"""Replay two BenchSeq IDs. Run from the Hy-Nomas repository root on one node."""

import argparse
from dataclasses import replace
from datetime import datetime
import hashlib
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import bench3
from latency_guard import supervisor, run_process, event, stamp, SafetyStop
from latency_ncu import select_shapes
from bench2 import complete
from benchseq import SequenceCase
from benchmark_5090 import collect
from seq_latency_report import (
    read,
    write,
    render,
    playback,
    perf,
    ncu_rows,
    native_file,
)


def plan(src, ids):
    settings = read(src / "benchseq.json")
    args = argparse.Namespace(**settings)
    args.dry_run = True  # normalize saved overrides; do not require local GPUs for --dry-run
    backend = settings.get("fp8_backend", "deepgemm")
    if backend not in ("deepgemm", "triton") or args.history != "recent":
        raise ValueError("Unrecognized BenchSeq backend or history")
    catalog = list(SequenceCase.catalog(args.tile, backend=backend))
    if len(set(ids)) != 2 or not all(1 <= i <= len(catalog) for i in ids):
        raise ValueError("Supply two distinct BenchSeq IDs in 1..16")
    selected = [catalog[i - 1] for i in ids]
    SequenceCase.prepare(args, selected)
    return args, selected


def signature(p):
    keys = (
        "prompt_sha256",
        "seed",
        "steps",
        "height",
        "width",
        "video_fps",
        "num_frames",
        "input_boundaries",
    )
    return [p[k] for k in keys] + [
        [
            [
                c[k]
                for k in (
                    "segment",
                    "chunk_latents",
                    "video_tokens",
                    "valid_text_tokens",
                    "q_slots",
                    "kv_slots",
                )
            ]
            for c in p["chunks"]
        ]
    ]


def monitor(folder, stop, interval):
    fields = "index,uuid,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm"
    try:
        with (folder / "gpu.csv").open("w", encoding="utf-8") as f:
            f.write("clock,gpu,uuid,util,mem_util,mib,watts,mhz\n")
            while not stop.is_set():
                t = time.perf_counter()
                data = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=" + fields,
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=8,
                    stderr=subprocess.STDOUT,
                )
                now = time.perf_counter()
                for line in data.splitlines():
                    f.write(f"{(t + now) / 2}," + line.replace(", ", ",") + "\n")
                f.flush()
                stop.wait(max(0.01, interval - (now - t)))
    except (OSError, subprocess.SubprocessError) as exc:
        (folder / "gpu_error.txt").write_text(str(exc), encoding="utf-8")


def launch(folder, cmd, env, interval, timeout, health):
    stop = threading.Event()
    sampler = threading.Thread(target=monitor, args=(folder, stop, interval), daemon=True)
    if interval:
        sampler.start()
    try:
        run_process(folder, cmd, env, timeout, health)
    finally:
        stop.set()
        if sampler.is_alive():
            sampler.join(10)
    if sampler.is_alive() or (folder / "gpu_error.txt").exists():
        raise SafetyStop(f"GPU monitoring failed in {folder}")


def ncu_command(folder, opts):
    from seq_latency_report import COUNTERS, PIPE_ALIASES

    # Match the available subset. Blackwell and older chips expose different pipes.
    metrics = "regex:^(" + "|".join(re.escape(v) for v in (*COUNTERS.values(), *PIPE_ALIASES.values())) + ")$"
    return [
        "ncu",
        "--target-processes",
        "application-only",
        "--clock-control",
        "none",
        "--nvtx",
        "--nvtx-include",
        "seq_measure/",
        "--kernel-name",
        "regex:" + opts.kernel,
        "--launch-count",
        str(opts.launches),
        "--export",
        str(native_file(folder, "ncu")),
        "--metrics",
        metrics,
        sys.executable,
        "latency_ncu.py",
        str(folder / "replay.json"),
    ]


def export_ncu(folder, health):
    # Read the native file offline. Do not depend on simultaneous --export and CSV output.
    cmd = [
        "ncu",
        "--import",
        str(native_file(folder, "ncu")),
        "--csv",
        "--page",
        "raw",
        "--print-units",
        "base",
        "--log-file",
        str(folder / "counters.csv"),
    ]
    run_process(folder, cmd, os.environ.copy(), 120, health, export=True)
    if not ncu_rows(folder):
        raise SafetyStop("No usable NCU counters. Inspect counters.csv and run.log")


def nsys_command(folder):
    return [
        "nsys",
        "profile",
        "--trace=cuda,nvtx",
        "--sample=none",
        "--cpuctxsw=none",
        "--cuda-flush-interval=0",
        "--capture-range=nvtx",
        "--nvtx-capture=seq_capture",
        "--capture-range-end=stop",
        "--wait=primary",
        "--output",
        str(native_file(folder, "nsys").with_suffix("")),
    ]


def same_record(folder, record):
    """Allow an intact legacy CUDA timeline for exactly the same inference command."""
    path = folder / "command.json"
    if not path.exists():
        return False
    old = read(path)
    if old == record:
        return True
    if folder.name != "nsys" or "--trace=cuda,nvtx,osrt" not in old.get("argv", []):
        return False
    old_cmd, new_cmd = old["argv"], record["argv"]
    if "bash" not in old_cmd or "bash" not in new_cmd:
        return False
    old_env = dict(record["env"])
    old_env.pop("HY_SEQ_TRACE_DIR", None)
    return (
        old_cmd[old_cmd.index("bash") :] == new_cmd[new_cmd.index("bash") :]
        and old.get("env") == old_env
        and old.get("signature") == record.get("signature")
    )


def measure(case, phase, folder, args, opts, case_id, ref, health):
    kind = phase.split("-")[0]
    count = 1 if kind == "ncu" else 8
    devices = [d.strip() for d in os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")[:count]]
    if len(set(devices)) != count or any(not d or d == "-1" for d in devices):
        raise ValueError(f"Need {count} distinct visible GPU(s)")
    timeout = opts.timeout
    replay = None
    if kind == "ncu":
        timeout = opts.ncu_timeout
        cmd = ncu_command(folder, opts)
        overrides = dict(CUDA_VISIBLE_DEVICES=devices[0], HY_SEQ_NCU="0")
        shapes = folder.parent / "modules" / "shapes.rank0.json"
        if not opts.dry_run:
            if not shapes.is_file() or not read(shapes.parent / "status.json").get("ok"):
                raise SafetyStop(f"Run modules first. Missing successful shapes: {shapes}")
            replay = dict(
                backend=case.vae_format,
                synthetic=True,
                bias=False,
                source_rank=0,
                shapes=select_shapes(read(shapes), case.vae_format),
            )
    else:
        cmd = bench3.command(case, kind, folder, args)
        overrides = dict(
            NCCL_SOCKET_IFNAME=os.getenv("NCCL_SOCKET_IFNAME", "lo"),
            NCCL_IB_DISABLE=os.getenv("NCCL_IB_DISABLE", "1"),
            HY_AR_KV_INT8_STORAGE="0",
            HY_DIT_COMPILE_PREPOST="0",
            HY_KV_ARCHIVE_DEVICE="cpu",
            HY_GRID_WARMUP=str(int(not args.no_warmup)),
            CUDA_VISIBLE_DEVICES=",".join(devices),
            HY_GRID_PASS=kind,
            HY_SEQ_LATENCY="1",
            HY_SEQ_NCU="0",
        )
        if kind == "nsys":
            timeout = opts.nsys_timeout
            overrides["NSYS_NVTX_PROFILER_REGISTER_ONLY"] = "0"
            overrides["HY_SEQ_TRACE_DIR"] = str((folder / "progress").resolve())
            cmd = nsys_command(folder) + cmd
    if opts.dry_run:
        print(
            folder,
            kind,
            "GPUs=",
            overrides["CUDA_VISIBLE_DEVICES"],
            "timeout=",
            timeout,
        )
        return
    record = dict(argv=cmd, env=overrides, signature=ref)
    if replay:
        record["replay"] = replay
    status = folder / "status.json"
    if status.exists() and read(status)["ok"] and same_record(folder, record):
        if kind in ("ncu", "nsys"):
            report = native_file(folder, kind)
            intact = report.is_file() and report.stat().st_size and (kind == "nsys" or ncu_rows(folder))
        else:
            intact = complete(folder, kind, 8)
        if intact:
            print("SKIP", folder, flush=True)
            return False
    if kind in ("ncu", "nsys") and not shutil.which(kind):
        raise SafetyStop(f"{kind} missing in PATH")
    root = folder.parent.parent
    print("CHECK", folder, flush=True)
    event(root, "check", path=str(folder))
    health.preflight(root, opts.wait8)
    if folder.exists():
        folder.rename(folder.with_name(folder.name + ".previous-" + str(time.time_ns())))
    folder.mkdir(parents=True)
    if kind == "nsys":
        (folder / "progress").mkdir()
    write(folder / "command.json", record)
    if replay:
        write(folder / "replay.json", replay)
    env = {**os.environ, **overrides}
    for key in ("HY_PROFILE_DIR", "HY_INFER_SAVE_FINAL_LATENTS_PATH", "HY_SEQ_GATE_DIR"):
        env.pop(key, None)
    if replay:
        for key in (
            "WORLD_SIZE",
            "RANK",
            "LOCAL_RANK",
            "LOCAL_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "HY_GRID_PASS",
            "HY_SEQ_LATENCY",
        ):
            env.pop(key, None)
    try:
        if kind == "nsys":
            # Every torchrun worker is on the same Linux node. Keep rendezvous
            # off shared storage and never reuse markers from interrupted runs.
            with tempfile.TemporaryDirectory(prefix="benchlatency-") as gate:
                env["HY_SEQ_GATE_DIR"] = str(Path(gate).resolve())
                launch(folder, cmd, env, 0, timeout, health)
                if not (Path(gate) / "closed").exists():
                    raise SafetyStop("NSYS target exited without completing the capture window")
        else:
            launch(folder, cmd, env, opts.interval if kind == "speed" else 0, timeout, health)
        if kind in ("ncu", "nsys"):
            report = native_file(folder, kind)
            if not report.is_file() or not report.stat().st_size:
                raise ValueError(f"No native {report.name}. Inspect run.log")
        if replay:
            export_ncu(folder, health)
        else:
            p = perf(folder)
            baseline = root / f"case-{case_id}.signature.json"
            expected = read(baseline) if baseline.exists() else ref
            actual = signature(p)
            if expected is not None and actual != expected:
                raise ValueError(f"Input or schedule differs between latency passes for Case {case_id}")
            if kind != "nsys":
                collect(folder, kind, "seg_ar", case.sparse, 8)
            if kind == "speed":
                playback(p, case.stream)
                if expected is None:
                    write(baseline, actual)
        health.postflight()
        write(status, dict(ok=True, utc=stamp()))
        return True
    except BaseException as exc:
        error = str(exc) or type(exc).__name__
        write(status, dict(ok=False, error=error, utc=stamp()))
        event(folder, "failed", error=error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path)
    parser.add_argument("--cases", type=int, nargs=2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--report", type=Path, help="regenerate HTML only")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check Xid monitoring and 8-GPU idleness only",
    )
    parser.add_argument(
        "--mode",
        choices=["both", "offline", "stream"],
        default="offline",
        help="Use BenchSeq's offline delivery by default. Choose both to also profile streaming.",
    )
    parser.add_argument("--repeat", type=int, default=1, help="speed samples per mode")
    parser.add_argument("--speed-only", action="store_true")
    parser.add_argument("--interval", type=float, default=0.25, help="GPU sampling seconds")
    parser.add_argument("--budget", type=float, default=1.0, help="startup and segment budget (seconds)")
    parser.add_argument("--nsight", action="store_true", help="Run all five phases in one command")
    parser.add_argument("--nsys", action="store_true", help="Include eight-rank CUDA and NVTX capture")
    parser.add_argument("--ncu", action="store_true", help="Include automatic single-GPU shape replay")
    parser.add_argument("--skip-nsight", action="store_true", help="Omit both Nsight phases for this run")
    parser.add_argument("--wait8", action="store_true", help="wait for idle GPUs before each pass")
    parser.add_argument(
        "--kernel",
        default=None,
        help="NCU kernel name regex for local replay",
    )
    parser.add_argument("--launches", type=int)
    parser.add_argument("--timeout", type=int)
    parser.add_argument("--nsys-timeout", type=int)
    parser.add_argument("--ncu-timeout", type=int)
    parser.add_argument("--dry-run", action="store_true")
    opts = parser.parse_args()
    if opts.check:
        with supervisor() as health:
            health.preflight(None, False)
            health.pause(1.2)
            print("Eight GPUs idle at check time. No workload launched.")
        return 0
    if opts.report:
        return 0 if render(opts.report) else 1
    requested = opts.nsight or opts.ncu or opts.nsys
    if requested and (opts.skip_nsight or opts.speed_only):
        parser.error("Do not combine profiling with --skip-nsight or --speed-only")
    if opts.resume:
        root = opts.resume
        saved = read(root / "latency.json")
        if opts.from_run or opts.cases or opts.output:
            parser.error("--resume restores inputs and IDs")
        prior = saved["options"]
        if prior.get("output") and Path(prior["output"]).resolve() == root.resolve():
            root = Path(prior["output"])
        for key in ("from_run", "cases", "mode", "repeat", "interval", "budget"):
            setattr(opts, key, prior[key])
        opts.wait8 = opts.wait8 or prior["wait8"]
        opts.from_run = Path(opts.from_run)
    else:
        prior = {}
        root = opts.output or Path("output") / datetime.now().strftime("latency_%Y%m%d_%H%M%S")
    plan_speed_only = bool(prior.get("speed_only", opts.speed_only)) and not requested
    opts.speed_only = opts.speed_only or plan_speed_only
    opts.nsys = opts.nsight or opts.nsys or prior.get("nsys", False)
    opts.ncu = opts.nsight or opts.ncu or prior.get("ncu", False)
    for key, default in dict(
        timeout=1800,
        nsys_timeout=900,
        ncu_timeout=600,
        launches=12,
        kernel="_gemm128|_quantize128|_vae_fp8_|gemm|Gemm|vectorized_elementwise_kernel",
    ).items():
        if getattr(opts, key) is None:
            setattr(
                opts,
                key,
                (prior.get(key) if prior.get("safe_schedule") else None) or default,
            )
    if (
        not opts.from_run
        or not opts.cases
        or min(
            opts.repeat,
            opts.launches,
            opts.ncu_timeout,
            opts.nsys_timeout,
            opts.timeout,
            opts.interval,
            opts.budget,
        )
        <= 0
    ):
        parser.error("Use --from-run DIR --cases A B. Counts and timeouts must be positive.")
    src = opts.from_run.resolve()
    args, selected = plan(src, opts.cases)
    modes = ["offline", "stream"] if opts.mode == "both" else [opts.mode]
    phases = [f"speed-{i + 1}" for i in range(opts.repeat)]
    if not opts.speed_only:
        phases.extend(("modules", "operators"))
        if opts.nsys and not opts.skip_nsight:
            phases.append("nsys")
        if opts.ncu and not opts.skip_nsight:
            phases.append("ncu")
    print("Scheduled:", ", ".join(phases), flush=True)
    jobs, metadata = [], []
    # Only legacy latency manifests carried the original speed signature.
    previous = {c["id"]: c.get("ref") for c in saved["cases"]} if opts.resume else {}
    for i, base in zip(opts.cases, selected):
        print(
            f"BenchSeq #{i}: {base.sequence} | DiT {base.compute} | KV {base.kv_precision} | "
            f"{'sparse' if base.sparse else 'dense'} | VAE {base.vae_format} | "
            f"{base.height}x{base.width} | SP{base.sp}/TP{base.tp}",
            flush=True,
        )
        ref = previous.get(i)
        for mode in modes:
            case = replace(base, stream=mode == "stream")
            name = f"case-{i}-{mode}"
            metadata.append(
                dict(
                    name=name,
                    id=i,
                    stream=case.stream,
                    sequence=case.sequence,
                    compute=case.compute,
                    kv=case.kv_precision,
                    sparse=case.sparse,
                    vae=case.vae_format,
                    ref=ref,
                )
            )
            jobs.append((case, name, i, ref))
    # One-shot exclusions do not discard prior results or the saved full plan.
    display = list(dict.fromkeys((saved["phases"] if opts.resume else []) + phases))
    manifest = dict(
        cases=metadata,
        phases=display,
        active_phases=phases,
        budget=opts.budget,
        warmup=not args.no_warmup,
        config_hash=hashlib.sha256((src / "benchseq.json").read_bytes()).hexdigest(),
        options={
            **vars(opts),
            "from_run": str(src),
            "output": str(root),
            "resume": None,
            "safe_schedule": True,
            "speed_only": plan_speed_only,
        },
    )
    if opts.resume and any(manifest[k] != saved[k] for k in ("config_hash", "cases", "warmup", "budget")):
        raise ValueError("Source manifest or signatures changed, use a new directory")
    if not opts.resume and not opts.dry_run:
        root.mkdir(parents=True, exist_ok=False)
        write(root / "latency.json", manifest)
    if opts.dry_run:
        return run_jobs(jobs, phases, root, args, opts, None)
    if not sys.platform.startswith("linux"):
        parser.error("Live profiling requires Linux")
    import fcntl

    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if opts.resume:
            write(root / "latency.json", manifest)
        with supervisor() as health:
            return run_jobs(jobs, phases, root, args, opts, health)


def run_jobs(jobs, phases, root, args, opts, health):
    report_ok = None
    for phase in phases:
        for case, name, case_id, ref in jobs:
            try:
                if health:
                    health.check()
                if not opts.dry_run and not phase.startswith("speed"):
                    if not any(
                        (f / "status.json").exists()
                        and read(f / "status.json").get("ok")
                        and complete(f, "speed", 8)
                        for f in (root / name).glob("speed-*")
                        if f.name[6:].isdigit()
                    ):
                        raise SafetyStop("Finish the normal speed run before profiling")
                ran = measure(case, phase, root / name / phase, args, opts, case_id, ref, health)
                if ran:
                    print("REPORT", root, flush=True)
                    report_ok = render(root)
                    health.check()
            except (Exception, KeyboardInterrupt) as exc:
                if opts.dry_run:
                    raise
                error = str(exc) or type(exc).__name__
                print(f"STOP {name}/{phase}: {error}", file=sys.stderr, flush=True)
                event(root, "stop", case=name, phase=phase, error=error)
                write(
                    root / "last_stop.json",
                    dict(utc=stamp(), case=name, phase=phase, error=error),
                )
                render(root)
                return 1
    if opts.dry_run:
        return 0
    if report_ok is None:
        print("REPORT", root, flush=True)
        report_ok = render(root)
    return 0 if report_ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (SafetyStop, OSError, subprocess.SubprocessError) as exc:
        sys.exit(f"STOP: {exc}")
