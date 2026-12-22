import csv
import json
from types import SimpleNamespace

import pytest

import bench3
import benchint8


def test_matrix_and_controls(tmp_path):
    cls = benchint8.ComputeCase
    cases = list(cls.matrix())
    assert len({c.label for c in cases}) == len(cases) == 36
    assert len(cls.matrix("quick")) == 3
    assert len(cls.matrix("offload")) == 72
    assert len(cls.matrix("dit-off")) == len(cls.matrix("all-off")) == 24
    assert all(c.dit_cpu != "off" for c in cases)
    for i in range(0, len(cases), 3):
        common = []
        for c in cases[i:i + 3]:
            args = SimpleNamespace(int8="w8", seed=7, overlap=64, overrides=[], config="cfg")
            opts = dict(a.split("=", 1) for a in bench3.command(c, "speed", tmp_path, args)[7:])
            assert opts.pop("inference.dit_w8a8") == c.compute
            assert opts["inference.dit_weight_quantization"] == "int8"
            assert opts["inference.torch_compile"] == "false"
            common.append(opts)
        assert common[0] == common[1] == common[2]
    with pytest.raises(SystemExit):
        benchint8.main(["--dry-run", "--", "inference.dit_w8a8=none"])


def test_quick_resume(tmp_path, monkeypatch):
    root = tmp_path / "result"
    cfg = tmp_path / "preset.yaml"
    cfg.write_text("name: test")
    w = tmp_path / "w8.safetensors"
    w.touch()
    calls = []
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(bench3.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(bench3, "complete", lambda *args: True)

    def collect(*args):
        mode = dict(a.split("=", 1) for a in calls[-1][7:])["inference.dit_w8a8"]
        t = {"none": 4, "img_mlp": 3, "all_linear": 2}[mode]
        return dict.fromkeys(bench3.SIGNATURE_KEYS, "same") | dict(
            actual_hw="480x832", seconds=t, peak_allocated_gib=10, generated_fps=24 / t)

    monkeypatch.setattr(bench3, "collect", collect)
    assert benchint8.main(["--suite", "quick", "--speed-only", "--config", str(cfg),
                           "--int8", str(w), "--output", str(root)]) == 0
    assert json.loads((root / "benchint8.json").read_text())["suite"] == "quick"
    assert not (root / "bench3.json").exists()
    assert benchint8.main(["--resume", str(root), "--speed-only"]) == 0
    assert len(calls) == 3
    with (root / "comparison.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert [float(r["speedup"]) for r in rows] == [4 / 3, 2]
    for _ in range(2):
        assert benchint8.main(["--resume", str(root), "--suite", "all-off", "--speed-only"]) == 0
        assert len(calls) == 27
