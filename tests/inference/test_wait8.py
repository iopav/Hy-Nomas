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
    monkeypatch.setattr(wait8.subprocess, "call", lambda cmd: calls.append((clock[0], cmd)) or 17)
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
