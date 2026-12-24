import json
from types import SimpleNamespace

import pytest

import bench3
import benchint8vae as grid
import report


def test_vae_backend_controls():
    cls = grid.VaeCase
    assert len(cls.matrix()) == 4 and len(cls.matrix("offload")) == 8
    assert {(c.vae_format, c.compute) for c in cls.matrix()} == {
        (fmt, scope) for fmt in ("bf16", "deepgemm-fp8") for scope in ("none", "all_linear")}
    assert all(c.vae_cpu and not c.stream for c in cls.matrix())
    assert len(cls.matrix("deepgemm-check")) == 1
    args = SimpleNamespace(int8="w8", seed=7, overlap=64, config="cfg", vae_fp8="pixel8",
                           overrides=["model.vae.checkpoint=pixel16", "inference.prompt=input.json"])
    for c in cls.catalog():
        assert c.text_cpu and c.dit_cpu == "off" and c.dit_precision == c.kv_precision == "int8"
        assert (c.height, c.width) == (480, 832)
        cmd = bench3.command(c, "speed", "out", args)[7:]
        opts = dict(a.split("=", 1) for a in cmd)
        assert len(opts) == len(cmd)
        assert opts["model.vae.checkpoint"] == ("pixel16" if c.vae_format == "bf16" else "pixel8")
        assert "model.vae.triton_fp8" not in opts and opts["model.vae.cutlass_fp8"] == "false"
        assert opts["inference.dit_w8a8"] == c.compute
        assert opts["model.vae.deepgemm_fp8"] == str(c.vae_format == "deepgemm-fp8").lower()
        assert opts["parallelism.dit_cpu_offload"] == opts["parallelism.dit_cpu_offload_for_decode"] == "false"
        assert opts["model.vae.vae_precision"] == "bf16"
        assert opts["inference.prompt"] == "input.json"


def test_separate_run(tmp_path, monkeypatch):
    old, root = tmp_path / "old", tmp_path / "vae"
    old.mkdir()
    cfg, w, pixel = [tmp_path / name for name in ("cfg.yaml", "w8", "fp8")]
    for path in (cfg, w, pixel):
        path.touch()
    (old / "benchint8.json").write_text(json.dumps({"int8":str(w)}))
    (old / "command.json").write_text(json.dumps({"argv":["bash","scripts/inference/inference_from_config.sh",
        str(cfg), "model.vae.checkpoint=pixel16", "inference.prompt=input.json", "inference.seed=123"]}))
    monkeypatch.setattr(grid, "validate_fp8_file", lambda path: None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    calls = []
    monkeypatch.setattr(bench3.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(bench3, "complete", lambda *args: True)
    monkeypatch.setattr(bench3, "collect", lambda *args: dict.fromkeys(bench3.SIGNATURE_KEYS, "same") |
                        dict(actual_hw="480x832", seconds=5, peak_allocated_gib=10, generated_fps=24))
    with pytest.raises(SystemExit):
        grid.main(["--resume", str(old)])
    assert grid.main(["--from-run", str(old), "--output", str(root), "--suite", "deepgemm-check",
                      "--vae-fp8", str(pixel), "--speed-only"]) == 0
    assert len(calls) == 1 and "model.vae.deepgemm_fp8=true" in calls[0]
    assert "inference.seed=123" in calls[0]
    assert (root / "benchint8vae.json").exists() and not (old / "benchint8vae.json").exists()
    assert grid.main(["--resume", str(root), "--speed-only"]) == 0 and len(calls) == 1
    assert grid.main(["--resume", str(root), "--suite", "all", "--speed-only"]) == 0
    assert len(calls) == 4 and len(report.load_run(root)[0]) == 4
