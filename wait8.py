"""Wait for eight idle GPUs and launch once. Run inside the inference container.

python wait8.py 1 --from-run output/grid_01
python wait8.py -- python bench2.py --from-run output/grid_01
python wait8.py --check
"""
import argparse
import csv
from datetime import datetime
import os
import shutil
import subprocess
import sys
import time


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


def wait(args):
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
                since = None
                report("Busy: " + ", ".join(busy))
            else:
                if since is None:
                    since = now
                report(f"All 8 GPUs idle for {int(now - since)}s")
                if now - since >= args.idle:
                    return True
            if args.check:
                return not busy
        time.sleep(args.interval)


def one_case(number, options, preview):
    import bench2

    original = bench2.matrix

    def selected(suite, tile):
        if suite != "all":
            raise ValueError("Case numbers use the full 36-case matrix. Omit --suite.")
        cases = original(suite, tile)
        case = list(cases)[number - 1]
        return {case: cases[case]}

    # Scope the selection to this process, preserving the existing runner and reports.
    bench2.matrix = selected
    try:
        return bench2.main((["--dry-run"] if preview else []) + options)
    finally:
        bench2.matrix = original


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--interval", type=int, default=10, help="poll interval in seconds")
    parser.add_argument("--idle", type=int, default=60, help="required idle seconds")
    parser.add_argument("--memory", type=int, default=512, help="maximum used MiB per GPU")
    parser.add_argument("--util", type=int, default=5, help="maximum GPU utilization percent")
    parser.add_argument("--check", action="store_true", help="check once without launching")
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
            if not 1 <= number <= 36:
                parser.error("Case number must be 1..36")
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
    if not wait(args):
        return 1
    if args.check:
        return 0
    report(f"Starting {'bench2 case ' if cmd[0].isdigit() else ''}{cmd[0]} once")
    if cmd[0].isdigit():
        return one_case(number, cmd[1:], False)
    return subprocess.call(cmd)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, csv.Error, OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
