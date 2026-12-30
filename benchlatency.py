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
import threading
import time

import bench3
from bench2 import complete
from benchseq import SequenceCase
from benchmark_5090 import collect
from seq_latency_report import read, write, render, playback, perf, ncu_rows, native_file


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
                    ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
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


def launch(folder, cmd, env, interval, timeout):
    stop = threading.Event()
    sampler = threading.Thread(target=monitor, args=(folder, stop, interval), daemon=True)
    if interval:
        sampler.start()
    try:
        with (folder / "run.log").open("w") as log:
            write(folder / "launch.json", dict(start=time.perf_counter()))
            proc = subprocess.Popen(
                cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                proc.wait(timeout=timeout or None)
            except BaseException:
                import signal

                if os.name == "posix":
                    import contextlib

                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGTERM)
                        time.sleep(1)
                        os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
                proc.wait()
                raise
            if proc.returncode:
                raise RuntimeError(f"Exit {proc.returncode}. See {folder}/run.log")
    finally:
        stop.set()
        if sampler.is_alive():
            sampler.join(10)


def ncu_command(folder, opts):
    from seq_latency_report import COUNTERS, PIPE_ALIASES

    # Match the available subset. Blackwell and older chips expose different pipes.
    metrics = "regex:^(" + "|".join(re.escape(v) for v in (*COUNTERS.values(), *PIPE_ALIASES.values())) + ")$"
    return [
        "ncu",
        "--target-processes",
        "all",
        "--clock-control",
        "none",
        "--nvtx",
        "--nvtx-include",
        "seq_measure/",
        "--kernel-id",
        "::regex:" + opts.kernel + ":1",
        "--launch-count",
        str(opts.launches),
        "--export",
        str(native_file(folder, "ncu")),
        "--section",
        "regex:^(SpeedOfLight.*|MemoryWorkloadAnalysis.*|ComputeWorkloadAnalysis|Occupancy|"
        "LaunchStats|SchedulerStats|WarpStateStats|InstructionStats)$",
        "--metrics",
        metrics,
        "--csv",
        "--page",
        "raw",
        "--print-units",
        "base",
        "--log-file",
        str(folder / "counters.csv"),
    ]


def nsys_command(folder):
    return [
        "nsys",
        "profile",
        "--trace=cuda,nvtx,osrt",
        "--sample=none",
        "--cpuctxsw=none",
        "--capture-range=nvtx",
        "--nvtx-capture=seq_capture",
        "--capture-range-end=stop",
        "--output",
        str(native_file(folder, "nsys").with_suffix("")),
    ]


def measure(case, phase, folder, args, opts, case_id, ref):
    kind = phase.split("-")[0]
    grid = "speed" if kind == "ncu" else kind
    cmd = bench3.command(case, grid, folder, args)
    # Use the same settings as a new BenchSeq run, not a previous launcher's environment.
    devices = os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")[:8]
    if len(set(devices)) != 8 or any(not d.strip() or d == "-1" for d in devices):
        raise ValueError("Need eight distinct visible GPUs")
    overrides = dict(
        NCCL_SOCKET_IFNAME=os.getenv("NCCL_SOCKET_IFNAME", "lo"),
        NCCL_IB_DISABLE=os.getenv("NCCL_IB_DISABLE", "1"),
        HY_AR_KV_INT8_STORAGE="0",
        HY_DIT_COMPILE_PREPOST="0",
        HY_KV_ARCHIVE_DEVICE="cpu",
        HY_GRID_WARMUP=str(int(not args.no_warmup)),
        CUDA_VISIBLE_DEVICES=",".join(devices),
        HY_GRID_PASS=grid,
        HY_SEQ_LATENCY="1",
        HY_SEQ_NCU=str(int(kind == "ncu")),
    )
    if kind == "ncu":
        cmd = ncu_command(folder, opts) + cmd
    elif kind == "nsys":
        overrides["NSYS_NVTX_PROFILER_REGISTER_ONLY"] = "0"
        cmd = nsys_command(folder) + cmd
    if opts.dry_run:
        print(folder, kind, "stream=", case.stream, "backend=", case.vae_format)
        return
    record = dict(argv=cmd, env=overrides, signature=ref)
    status = folder / "status.json"
    if status.exists() and read(status)["ok"] and read(folder / "command.json") == record:
        if kind in ("ncu", "nsys"):
            report = native_file(folder, kind)
            intact = report.is_file() and report.stat().st_size and (kind == "nsys" or ncu_rows(folder))
        else:
            intact = complete(folder, grid, 8)
        if intact:
            print("SKIP", folder, flush=True)
            return
    if folder.exists():
        folder.rename(folder.with_name(folder.name + ".previous-" + str(time.time_ns())))
    folder.mkdir(parents=True)
    write(folder / "command.json", record)
    env = {**os.environ, **overrides}
    for key in ("HY_PROFILE_DIR", "HY_INFER_SAVE_FINAL_LATENTS_PATH"):
        env.pop(key, None)
    print("RUN", folder, flush=True)
    try:
        if kind in ("ncu", "nsys") and not shutil.which(kind):
            raise ValueError(f"{kind} missing in PATH")
        if opts.wait8:
            from wait8 import wait

            wait(argparse.Namespace(memory=512, util=5, idle=60, interval=10, check=False))
        launch(
            folder,
            cmd,
            env,
            opts.interval if kind == "speed" else 0,
            opts.ncu_timeout if kind == "ncu" else opts.timeout,
        )
        p = perf(folder)
        baseline = folder.parent.parent / f"case-{case_id}.signature.json"
        expected = read(baseline) if baseline.exists() else ref
        actual = signature(p)
        if expected is not None and actual != expected:
            raise ValueError(f"Input or schedule differs between latency passes for Case {case_id}")
        if kind in ("ncu", "nsys"):
            report = native_file(folder, kind)
            if not report.is_file() or not report.stat().st_size:
                raise ValueError(f"No native {report.name}. Inspect run.log")
            if kind == "ncu" and not ncu_rows(folder):
                raise ValueError("No usable NCU counters. Inspect counters.csv and run.log")
        else:
            collect(folder, grid, "seg_ar", case.sparse, 8)
            if kind == "speed":
                playback(p, case.stream)
                if expected is None:
                    write(baseline, actual)
        write(status, dict(ok=True))
    except Exception as exc:
        write(status, dict(ok=False, error=str(exc)))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path)
    parser.add_argument("--cases", type=int, nargs=2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--report", type=Path, help="regenerate HTML only")
    parser.add_argument(
        "--mode", choices=["both", "offline", "stream"], default="offline",
        help="Use BenchSeq's offline delivery by default. Choose both to also profile streaming.",
    )
    parser.add_argument("--repeat", type=int, default=1, help="speed samples per mode")
    parser.add_argument("--speed-only", action="store_true")
    parser.add_argument("--interval", type=float, default=0.25, help="GPU sampling seconds")
    parser.add_argument("--budget", type=float, default=1.0, help="startup and segment budget (seconds)")
    parser.add_argument("--ncu", action="store_true")
    parser.add_argument("--nsys", action="store_true", help="record an eight-rank Systems timeline")
    parser.add_argument("--nsight", action="store_true", help="run both --ncu and --nsys as separate passes")
    parser.add_argument("--wait8", action="store_true", help="wait for idle GPUs before each pass")
    parser.add_argument(
        "--kernel",
        default="_gemm128|_quantize128|_vae_fp8_|flex_attention|flex_attn|vectorized_elementwise_kernel|bf16.*gemm",
    )
    parser.add_argument("--launches", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=0)
    parser.add_argument("--ncu-timeout", type=int, default=1800)
    parser.add_argument("--dry-run", action="store_true")
    opts = parser.parse_args()
    if opts.nsight:
        opts.ncu = opts.nsys = True
    del opts.nsight
    if opts.report:
        render(opts.report)
        return 0
    if opts.resume:
        root = opts.resume
        saved = read(root / "latency.json")
        if opts.from_run or opts.cases or opts.output:
            parser.error("--resume restores inputs and IDs")
        for key, val in saved["options"].items():
            if key in ("ncu", "nsys"):
                setattr(opts, key, getattr(opts, key) or val)
                continue
            if key not in ("dry_run", "output", "resume", "report"):
                setattr(opts, key, val)
        opts.from_run = Path(opts.from_run)
    else:
        root = opts.output or Path("output") / datetime.now().strftime("latency_%Y%m%d_%H%M%S")
    if (
        not opts.from_run
        or not opts.cases
        or min(opts.repeat, opts.launches, opts.ncu_timeout, opts.interval, opts.budget) <= 0
        or opts.timeout < 0
    ):
        parser.error("Use --from-run DIR --cases A B. Counts, sampling and budget must be positive.")
    src = opts.from_run.resolve()
    args, selected = plan(src, opts.cases)
    modes = ["offline", "stream"] if opts.mode == "both" else [opts.mode]
    phases = [f"speed-{i + 1}" for i in range(opts.repeat)]
    if not opts.speed_only:
        phases += ["modules", "operators"]
    if opts.nsys:
        phases.append("nsys")
    if opts.ncu:
        phases.append("ncu")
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
    manifest = dict(
        cases=metadata,
        phases=phases,
        budget=opts.budget,
        warmup=not args.no_warmup,
        config_hash=hashlib.sha256((src / "benchseq.json").read_bytes()).hexdigest(),
        options={**vars(opts), "from_run": str(src), "output": str(root), "resume": None},
    )
    if opts.resume:
        # Permit adding profiling passes, without changing previously selected inputs.
        saved["options"].update(nsys=opts.nsys, ncu=opts.ncu)
        saved["phases"] = phases
        if manifest != saved:
            raise ValueError("Source manifest or signatures changed, use a new directory")
    if not opts.resume and not opts.dry_run:
        root.mkdir(parents=True, exist_ok=False)
        write(root / "latency.json", manifest)
    # Prevent concurrent resume jobs from moving another launcher's active output.
    if not opts.dry_run and os.name == "posix":
        import fcntl

        with (root / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if opts.resume:
                write(root / "latency.json", manifest)
            return run_jobs(jobs, phases, root, args, opts)
    if opts.resume and not opts.dry_run:
        write(root / "latency.json", manifest)
    return run_jobs(jobs, phases, root, args, opts)


def run_jobs(jobs, phases, root, args, opts):
    succeeded = set()
    for phase in phases:
        for case, name, case_id, ref in jobs:
            if name not in succeeded and not phase.startswith("speed"):
                continue
            try:
                measure(case, phase, root / name / phase, args, opts, case_id, ref)
                if phase.startswith("speed"):
                    succeeded.add(name)
            except Exception as exc:
                print(f"{name}/{phase}: {exc}", file=sys.stderr)
                if opts.dry_run:
                    raise
            if not opts.dry_run:
                render(root)
    return 0 if opts.dry_run or render(root) else 1


if __name__ == "__main__":
    sys.exit(main())
