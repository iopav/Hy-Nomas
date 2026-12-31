"""Wait for eight idle GPUs and retry failed passes until success or Ctrl+C.

python wait8.py 1 --from-run output/grid_01
python wait8.py -- python bench2.py --from-run output/grid_01
python wait8.py --check
"""
import argparse
import csv
from datetime import datetime
import json
import os
import shutil
import subprocess
import sys
import time


POLICY = "HY_WAIT8_POLICY"
GRIDS = {"bench2.py", "bench3.py", "benchint8.py", "benchint8vae.py", "benchseq.py", "benchmark_5090.py"}


def report(message):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def query(selector):
    data = subprocess.check_output(
        ["nvidia-smi", selector, "--format=csv,noheader,nounits"],
        text=True, stderr=subprocess.STDOUT, timeout=15,
    )
    return [row for row in csv.reader(data.splitlines(), skipinitialspace=True) if row]


def busy_gpus(memory, util):
    rows = query("--query-gpu=index,uuid,memory.used,utilization.gpu")
    devices = {}
    for index, uuid, used, load in rows:
        index, used, load = int(index), int(used), int(load)
        if not uuid.startswith("GPU-") or used < 0 or not 0 <= load <= 100:
            raise ValueError(f"Invalid GPU telemetry for GPU {index}")
        devices[uuid] = (index, used, load)
    if len(rows) != 8 or len(devices) != 8 or len({d[0] for d in devices.values()}) != 8:
        raise ValueError(f"Expected exactly 8 distinct GPUs from nvidia-smi, got {len(rows)} rows")
    active = set()
    for uuid, pid in query("--query-compute-apps=gpu_uuid,pid"):
        if uuid not in devices or not pid.isdigit():
            raise ValueError("Unrecognized GPU process data")
        active.add(uuid)
    return [f"GPU{i} {used}MiB {load}%" + (" compute" if uuid in active else "")
            for uuid, (i, used, load) in devices.items()
            if uuid in active or used > memory or load > util]


def wait(args, *, recheck=False):
    since = None
    while True:
        try:
            busy = busy_gpus(args.memory, args.util)
        except (ValueError, csv.Error, OSError, subprocess.SubprocessError) as exc:
            if args.check:
                raise
            report(f"Cannot verify idle GPUs, retrying: {exc}")
            since = None
        else:
            now = time.monotonic()
            if busy:
                recheck = False
                since = None
                report("Busy: " + ", ".join(busy))
            else:
                if since is None:
                    since = now
                report(f"All 8 GPUs idle for {int(now - since)}s")
                if recheck or now - since >= args.idle:
                    return True
            if args.check:
                return not busy
        recheck = False
        time.sleep(args.interval)


def monitored(jobs, results, *, grid5090=False, dry_run=False):
    """Yield indexed passes. The caller persists the result before requesting another."""
    policy = os.environ.get(POLICY)
    if not policy or dry_run:
        yield from enumerate(jobs, 1)
        return
    args = argparse.Namespace(**json.loads(policy), check=False)
    pending = list(enumerate(jobs, 1))
    retry = False
    while pending:
        again, blocked = [], set()
        for i, job in pending:
            if grid5090:
                label, phase, path = job[:3]
            else:
                case, _, phase, path = job[:4]
                label = case.label
            key = (label, phase)
            if key[0] in blocked:
                again.append((i, job))
                continue
            if grid5090 and job[-1] is None:
                yield i, job
                continue
            if retry and args.idle == 0:
                time.sleep(args.interval)
            wait(args, recheck=not retry)
            yield i, job
            retry = results[key]["status"] == "failed"
            if retry:
                report(f"Failed {path}. Waiting for all GPUs again; queued for retry.")
                again.append((i, job))
                if phase == "speed":
                    blocked.add(key[0])
        pending = again
        if pending:
            report(f"Retry sweep: {len(pending)} unfinished passes")


def one_case(number, options, preview):
    import bench2

    return bench2.main(["--case", str(number)] + (["--dry-run"] if preview else []) + options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--interval", type=int, default=10, help="poll interval in seconds")
    parser.add_argument("--idle", type=int, default=60, help="required idle seconds")
    parser.add_argument("--memory", type=int, default=512, help="maximum used MiB per GPU")
    parser.add_argument("--util", type=int, default=5, help="maximum GPU utilization percent")
    parser.add_argument("--check", action="store_true", help="check once without launching")
    parser.add_argument("--once", action="store_true", help="only wait at launch, without retries")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    cmd = args.command
    if cmd[:1] == ["--"]:
        cmd = cmd[1:]
    if args.interval < 1 or args.idle < 0 or args.memory < 0 or not 0 <= args.util <= 100:
        parser.error("Invalid interval, idle duration or GPU thresholds")
    if args.check == bool(cmd):
        parser.error("Use --check alone, a case number, or -- followed by a command")
    if not args.check:
        if cmd[0].isdigit():
            number = int(cmd[0])
            report(f"Preview of bench2 case {number}. Output timestamp is assigned at launch.")
            one_case(number, cmd[1:], True)
            if "--dry-run" in cmd:
                return 0
        elif not shutil.which(cmd[0]):
            parser.error(f"Executable not found: {cmd[0]}")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            ids = [s.strip() for s in visible.split(",")]
            if len(ids) != 8 or len(set(ids)) != 8 or "" in ids or "-1" in ids:
                parser.error("CUDA_VISIBLE_DEVICES must expose eight distinct GPUs")
    if not shutil.which("nvidia-smi"):
        parser.error("nvidia-smi not found")
    if args.check:
        return 0 if wait(args) else 1
    if cmd[0].isdigit():
        cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "bench2.py"),
               "--case", str(number), *cmd[1:]]
    grid = any(os.path.basename(token) in GRIDS for token in cmd[:3])
    env = os.environ.copy()
    env.pop(POLICY, None)
    # Let the latency supervisor own signals, Xid checks and retries. An outer
    # subprocess.call could kill it on Ctrl+C before its workers were reaped.
    if any(os.path.basename(token) == "benchlatency.py" for token in cmd[:3]):
        if (args.memory, args.util, args.interval, args.idle) != (512, 5, 10, 60):
            parser.error("BenchLatency uses its own idle thresholds. Use benchlatency.py --wait8")
        if "--wait8" not in cmd:
            cmd.append("--wait8")
        os.execvpe(cmd[0], cmd, env)
    if grid and not args.once:
        env[POLICY] = json.dumps({k: getattr(args, k) for k in ("memory", "util", "idle", "interval")})
    while True:
        wait(args)
        report(f"Starting {cmd[0]}")
        code = subprocess.call(cmd, env=env)
        # Grids retry inside the scheduler to preserve --output and the original inputs.
        # A scheduler-level error (e.g. invalid arguments) cannot be fixed by GPU idleness.
        if grid or args.once or code in (0, 130, -2):
            return code
        report(f"Command exited {code}. Waiting to retry.")
        if args.idle == 0:
            time.sleep(args.interval)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, csv.Error, OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
