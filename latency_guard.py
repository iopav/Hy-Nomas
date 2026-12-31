"""Linux-only supervision for BenchLatency. Never select processes by name or GPU."""

from contextlib import contextmanager
from datetime import datetime, timezone
import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def event(folder, action, **data):
    with (folder / "events.jsonl").open("a", encoding="utf-8") as out:
        print(
            json.dumps({"utc": stamp(), "action": action, **data}, ensure_ascii=False),
            file=out,
        )


class SafetyStop(RuntimeError):
    pass


def suspicious_gpus(busy):
    return [s for s in busy if re.fullmatch(r"GPU\d+ (?:\d|[1-9]\d)MiB 100%", s)]


def trace_progress(folder):
    """Last complete marker per rank, even if a worker died while writing its log."""
    progress = {}
    for path in sorted((folder / "progress").glob("rank*.jsonl")):
        try:
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 1024))
                lines = stream.read().splitlines()
        except OSError:
            continue
        for line in reversed(lines):
            try:
                row = json.loads(line)
                if row["stage"] != "failed":
                    progress[path.stem] = f"{row['stage']} #{row['count']}"
                    break
            except (ValueError, KeyError, TypeError):
                continue
    return progress


@contextmanager
def supervisor():
    """Adopt orphaned torchrun workers even when they create their own sessions."""
    if not sys.platform.startswith("linux"):
        raise SafetyStop("Live profiling requires Linux. --dry-run and --report work offline.")
    import psutil

    if psutil.Process().children():
        raise SafetyStop("Run benchlatency.py as a standalone process")
    libc = ctypes.CDLL(None, use_errno=True)
    # Linux PR_SET_CHILD_SUBREAPER. The CLI owns no background jobs at entry.
    if libc.prctl(36, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "Cannot enable child subreaper")
    old = {}
    cancelled = []

    def request_stop(sig, frame):
        # Do not raise inside Popen, JSON writes, or a second time during cleanup.
        cancelled.append(signal.Signals(sig).name)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        old[sig] = signal.signal(sig, request_stop)
    guard = Health(cancelled)
    try:
        yield guard
    finally:
        guard.close()
        for sig, handler in old.items():
            signal.signal(sig, handler)


class Health:
    """Keep NVML event waits off the launcher's main thread, including during teardown."""

    def __init__(self, cancelled):
        self.cancelled = cancelled
        self.stop = threading.Event()
        self.worker = None
        self.error = None
        self.beat = None
        self.source = None

    def close(self):
        self.stop.set()
        if self.worker:
            self.worker.join(2)

    def _events(self):
        import pynvml as nv

        nv.nvmlInit()
        try:
            events = nv.nvmlEventSetCreate()
            try:
                count = nv.nvmlDeviceGetCount()
                if not count:
                    raise SafetyStop("No GPUs visible to NVML")
                for i in range(count):
                    gpu = nv.nvmlDeviceGetHandleByIndex(i)
                    nv.nvmlDeviceRegisterEvents(gpu, nv.nvmlEventTypeXidCriticalError, events)
                self.source = "NVML Xid"
                while not self.stop.is_set():
                    self.beat = time.monotonic()
                    try:
                        record = nv.nvmlEventSetWait(events, 500)
                    except nv.NVMLError_Timeout:
                        continue
                    self.error = f"New GPU Xid {record.eventData}. Inspect the host kernel log."
                    return
            finally:
                nv.nvmlEventSetFree(events)
        finally:
            nv.nvmlShutdown()

    def _watch(self):
        try:
            self._events()
        except Exception as exc:
            if self.source:
                self.error = f"Lost Xid monitor: {exc}"
            else:
                # Some GeForce devices do not expose NVML event subscriptions.
                # No sudo, no log clearing. Establish a baseline before launching.
                try:
                    previous = None
                    while not self.stop.is_set():
                        log = subprocess.check_output(
                            ["dmesg", "--color=never"],
                            timeout=4,
                            text=True,
                            errors="replace",
                            stderr=subprocess.STDOUT,
                        )
                        xids = [line for line in log.splitlines() if re.search(r"NVRM:.*\bXid\b", line)]
                        if previous is not None:
                            for line in xids:
                                if line not in previous:
                                    self.error = line
                                    return
                        previous = set(xids)
                        self.source = "dmesg"
                        self.beat = time.monotonic()
                        self.stop.wait(1)
                except Exception as err:
                    self.error = f"Cannot monitor Xid (NVML: {exc}, dmesg: {err}). No job launched."

    def check(self):
        if self.cancelled:
            raise SafetyStop("Cancelled by " + self.cancelled[0])
        if self.error:
            raise SafetyStop(self.error)
        if self.beat is not None and time.monotonic() - self.beat > 8:
            raise SafetyStop("GPU health monitor stopped responding")

    def start(self):
        if not self.worker:
            self.worker = threading.Thread(target=self._watch, daemon=True)
            self.worker.start()
            end = time.monotonic() + 10
            while self.beat is None:
                self.check()
                if time.monotonic() > end:
                    raise SafetyStop("GPU health monitor initialization timed out")
                time.sleep(0.1)
            print("Xid monitor:", self.source, flush=True)
        self.check()

    def pause(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.check()
            time.sleep(min(0.25, max(0, end - time.monotonic())))
        self.check()

    def preflight(self, folder, wait8):
        from wait8 import busy_gpus

        self.start()
        if folder:
            event(folder, "preflight", monitor=self.source, wait8=wait8)
        since = suspect = None
        while True:
            self.check()
            busy = busy_gpus(512, 5)
            self.check()
            now = time.monotonic()
            # An idle-looking card at 100% can be stuck after an abnormal exit.
            suspicious = suspicious_gpus(busy)
            if suspicious:
                if suspect is None:
                    suspect = now
                if now - suspect >= 30:
                    raise SafetyStop(f"Stuck utilization without a compute PID: {suspicious}")
            else:
                suspect = None
            if busy:
                if not wait8:
                    raise SafetyStop(f"GPUs not idle: {busy}. Use --wait8 to wait.")
                since = None
                print("Busy:", ", ".join(busy), flush=True)
            else:
                if since is None:
                    since = now
                if not wait8 or now - since >= 60:
                    return
                print(f"All 8 GPUs idle for {int(now - since)}s", flush=True)
            self.pause(10)

    def postflight(self):
        from wait8 import busy_gpus

        for _ in range(3):
            self.check()
            suspect = suspicious_gpus(busy_gpus(512, 5))
            self.check()
            if not suspect:
                return
            self.pause(2)
        raise SafetyStop(f"High utilization after exit with no compute PID: {suspect}")


def descendants(proc):
    """Only this standalone CLI's children, including any adopted orphans."""
    import psutil

    proc.poll()
    live = []
    for child in psutil.Process().children(recursive=True):
        try:
            if child.status() == psutil.STATUS_ZOMBIE:
                if child.ppid() == os.getpid() and child.pid != proc.pid:
                    try:
                        os.waitpid(child.pid, os.WNOHANG)
                    except ChildProcessError:
                        pass
                continue
            # External probes run in the parent, not in the workload.
            if child.ppid() == os.getpid() and child.name() in ("nvidia-smi", "dmesg"):
                continue
            live.append(child)
        except psutil.NoSuchProcess:
            continue
    return live


def describe(children):
    import psutil

    result = []
    for p in children:
        try:
            result.append(
                dict(
                    pid=p.pid,
                    ppid=p.ppid(),
                    pgid=os.getpgid(p.pid),
                    born=p.create_time(),
                    name=p.name(),
                    state=p.status(),
                )
            )
        except (psutil.NoSuchProcess, ProcessLookupError):
            pass
    return result


def cleanup(proc, folder, grace=35):
    """psutil checks PID reuse before signalling. Rescan even if the launcher exited."""
    import psutil

    for sig, duration in ((signal.SIGTERM, grace), (signal.SIGKILL, 5)):
        deadline = time.monotonic() + duration
        sent = set()
        while True:
            children = descendants(proc)
            if not children:
                proc.poll()
                return
            fresh = [p for p in children if p not in sent]
            if fresh:
                print(sig.name, [p.pid for p in fresh], flush=True)
                try:
                    event(folder, "cleanup", signal=sig.name, processes=describe(fresh))
                except OSError:
                    pass  # Disk-full must not prevent cleanup.
                for p in fresh:
                    try:
                        p.send_signal(sig)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                    sent.add(p)
            if time.monotonic() >= deadline:
                break
            time.sleep(0.25)
    raise SafetyStop(f"Unreaped workload processes: {describe(descendants(proc))}")


def run_process(folder, cmd, env, timeout, health, *, export=False):
    from seq_latency_report import write

    health.check()
    started = time.perf_counter()
    with (folder / "run.log").open("a", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            info = dict(start=started, utc=stamp(), pid=proc.pid, pgid=proc.pid, timeout=timeout)
            if not export:
                write(folder / "launch.json", info)
            event(folder, "export" if export else "launch", **info)
            print(f"RUN {folder} pid={proc.pid} timeout={timeout}s", flush=True)
            deadline = started + timeout
            heartbeat = started
            while proc.poll() is None:
                health.check()
                if (folder / "gpu_error.txt").exists():
                    raise SafetyStop(f"GPU sampling failed. See {folder}/gpu_error.txt")
                now = time.perf_counter()
                if now >= deadline:
                    raise SafetyStop(f"Timed out after {timeout}s")
                if now >= heartbeat:
                    children = describe(descendants(proc))
                    markers = trace_progress(folder)
                    event(folder, "running", processes=children, markers=markers)
                    print(
                        f"{folder}: {int(now - started)}s, {len(children)} processes",
                        markers or "",
                        flush=True,
                    )
                    heartbeat = now + 30
                time.sleep(0.5)
            health.check()
            if proc.returncode:
                raise SafetyStop(f"Exit {proc.returncode}. See {folder}/run.log")
            # A successful launcher exit alone does not certify that ranks exited.
            for _ in range(10):
                if not descendants(proc):
                    break
                health.pause(0.5)
            if descendants(proc):
                raise SafetyStop("Launcher exited with live descendants")
            health.pause(1.2)
            event(folder, "exit", code=0)
        except BaseException as exc:
            try:
                event(
                    folder, "stopping", error=str(exc), code=proc.returncode, markers=trace_progress(folder)
                )
            finally:
                cleanup(proc, folder)
            raise
