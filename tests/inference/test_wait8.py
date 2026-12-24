import csv
import json
import subprocess

import pytest

import wait8


def telemetry():
    return [[str(i), f"GPU-{i}", "20", "0"] for i in range(8)]


def test_busy(monkeypatch):
    rows = telemetry()
    rows[2][2] = "513"
    rows[4][3] = "6"
    monkeypatch.setattr(wait8, "query", lambda q: rows if "index" in q else [["GPU-1", "987"]])
    assert [s.split()[0] for s in wait8.busy_gpus(512, 5)] == ["GPU1", "GPU2", "GPU4"]


def test_incomplete(monkeypatch):
    rows = telemetry()
    monkeypatch.setattr(wait8, "query", lambda q: rows)
    rows[2][2] = "N/A"
    with pytest.raises(ValueError):
        wait8.busy_gpus(512, 5)
    rows.pop(2)
    with pytest.raises(ValueError):
        wait8.busy_gpus(512, 5)


def test_reset_and_launch_once(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(wait8.shutil, "which", lambda name: name)
    states = iter([[], ["busy"], [], None, [], [], []])
    def sample(*args):
        state = next(states)
        if state is None:
            raise ValueError("unknown")
        return state
    clock = [0]
    calls = []
    monkeypatch.setattr(wait8, "busy_gpus", sample)
    monkeypatch.setattr(wait8.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(wait8.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    def launch(cmd, env):
        assert json.loads(env[wait8.POLICY])["idle"] == 20
        calls.append((clock[0], cmd))
        return 17
    monkeypatch.setattr(wait8.subprocess, "call", launch)
    cmd = ["python", "bench2.py", "--", "dit_weight=/d/a b"]
    assert wait8.main(["--idle", "20", "--", *cmd]) == 17
    assert calls == [(60, cmd)]


def test_case_preview(capsys):
    import bench2
    original = bench2.matrix
    for i, case in enumerate(original("all", 0), 1):
        assert wait8.main([str(i), "--dry-run"]) == 0
        output = capsys.readouterr().out
        assert "[3/3]" in output and case.label in output
        assert bench2.matrix is original


def test_busy_between_passes_and_retry(tmp_path, monkeypatch):
    import benchint8vae
    import bench3

    root = tmp_path / "vae"
    cfg = tmp_path / "preset.yaml"
    cfg.write_text("name: test")
    w = tmp_path / "w8"
    w.touch()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv(wait8.POLICY, json.dumps(dict(interval=10, idle=20, memory=512, util=5)))
    clock, launches = [0], []
    monkeypatch.setattr(wait8.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(wait8.time, "sleep", lambda t: clock.__setitem__(0, clock[0]+t))
    checks = iter([[], ["taken"], [], [], [], [], ["taken"], [], [], [], [], [], [], [], []])
    monkeypatch.setattr(wait8, "busy_gpus", lambda *args: next(checks))
    def launch(cmd, env, **kwargs):
        phase = env["HY_GRID_PASS"]
        launches.append((phase, clock[0]))
        if len(launches) in (1, 3):
            raise subprocess.CalledProcessError(1, cmd)
    monkeypatch.setattr(subprocess, "run", launch)
    info = dict.fromkeys(bench3.SIGNATURE_KEYS, "ok")
    info.update(actual_hw="480x832", generated_fps=12, seconds=1, peak_allocated_gib=8)
    monkeypatch.setattr(bench3, "collect", lambda *a: info)
    assert benchint8vae.main(["--suite", "bf16", "--case", "1", "--config", str(cfg),
                              "--int8", str(w), "--output", str(root)]) == 0
    assert launches == [("speed", 0), ("speed", 30), ("modules", 30), ("operators", 60), ("modules", 60)]
    with (root / "summary.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3 and all(r["status"] == "ok" for r in rows)
    assert len(list(root.glob("*/*.previous_*"))) == 2


def test_generic_retry_and_interrupt(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(wait8.shutil, "which", lambda name: name)
    waits = []
    monkeypatch.setattr(wait8, "wait", lambda args: waits.append(1) or True)
    codes = iter([1, 1, 0, 130, 1])
    monkeypatch.setattr(subprocess, "call", lambda *a, **kw: next(codes))
    assert wait8.main(["--", "demo"]) == 0 and len(waits) == 3
    assert wait8.main(["--", "demo"]) == 130 and len(waits) == 4
    assert wait8.main(["--once", "--", "demo"]) == 1 and len(waits) == 5


def test_recheck_after_success_and_ctrl_c(monkeypatch):
    monkeypatch.setenv(wait8.POLICY, json.dumps(dict(interval=5, idle=10, memory=512, util=5)))
    samples = iter([[], ["busy"], [], [], []])
    clock = [0]
    monkeypatch.setattr(wait8.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(wait8.time, "sleep", lambda t: clock.__setitem__(0, clock[0]+t))
    monkeypatch.setattr(wait8, "busy_gpus", lambda *a: next(samples))
    jobs = [("a", phase, phase, "cmd") for phase in ("speed", "modules", "operators")]
    results = {}
    it = wait8.monitored(jobs, results, grid5090=True)
    assert next(it)[0] == 1
    results["a", "speed"] = {"status": "ok"}
    assert next(it)[0] == 2 and clock[0] == 15
    results["a", "modules"] = {"status": "failed"}
    def interrupt(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(wait8, "busy_gpus", interrupt)
    with pytest.raises(KeyboardInterrupt):
        next(it)
