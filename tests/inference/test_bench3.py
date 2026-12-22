import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

import bench2
import bench3
import report


def test_optional_offload(tmp_path):
    cls = bench3.QuantCase
    ids = {c: i for i, c in enumerate(cls.catalog(), 1)}
    assert [ids[c] for c in cls.matrix("dit-off")] == [10, 12, 14, 16, 26, 28, 30, 32]
    assert [ids[c] for c in cls.matrix("all-off")] == list(range(69, 77))
    assert len(cls.matrix("offload")) == 24
    args = SimpleNamespace(int8="w8", config="cfg", overlap=64, seed=42, overrides=[])
    for c in cls.matrix("all-off"):
        bases = [base for _, base in report.comparison_bases(c)]
        phase, = [b for b in bases if b in cls.matrix("quant")]
        dit, = [b for b in bases if b in cls.matrix("dit-off")]
        common = []
        for case, enabled, keep in [(phase, "true", "true"), (dit, "false", "true"), (c, "false", "false")]:
            opts = dict(x.split("=", 1) for x in bench3.command(case, "speed", tmp_path, args)[7:])
            assert opts.pop("parallelism.dit_cpu_offload") == enabled
            assert opts["parallelism.dit_cpu_offload_for_decode"] == "false"
            assert opts.pop("parallelism.text_encoder_cpu_offload") == opts.pop("model.vae.cpu_offload") == keep
            common.append(opts)
        assert common[0] == common[1] == common[2]


def test_matrix(tmp_path, capsys):
    cases = list(bench3.QuantCase.matrix())
    assert len(cases) == len({c.label for c in cases}) == 28
    assert {(c.sp, c.tp) for c in cases} == {(8, 1), (1, 8)}
    assert [c.height for c in cases[:16]] == [720] * 8 + [480] * 8
    assert list(bench3.QuantCase.matrix("quant")) == cases[:16]
    assert list(bench3.QuantCase.matrix("tp")) == cases[16:24]
    assert list(bench3.QuantCase.matrix("sp-int8")) == cases[24:]
    assert list(bench3.QuantCase.matrix("parallel")) == cases[16:]
    for kv in ("bf16", "int8"):
        assert {bench2.Case.label.fget(c) for c in cases[16:24] if c.kv_precision == kv} == {
            c.label for c in bench2.matrix("tp", 0) if c.sp * c.tp == 8}
    assert all(c.tp == 1 and c.dit_precision == "int8" for c in cases[24:])
    assert bench3.main(["--dry-run"]) == 0
    assert "[84/84]" in capsys.readouterr().out
    args = SimpleNamespace(bf16="base", int8="quant", config="cfg", overlap=64, seed=42, overrides=[])
    for case in cases:
        cmd = bench3.command(case, "speed", tmp_path, args)
        assert cmd[3:7] == ["--sp-size", str(case.sp), "--tp-size", str(case.tp)]
        opts = dict(x.split("=", 1) for x in cmd[7:])
        assert len(opts) == len(cmd[7:])
        assert case.dit_cpu in ("phase", "decode")
        assert opts["inference.sliding_window.enabled"] == "true"
        assert opts["inference.sliding_window.sampling"] == "recent"
        assert opts["inference.sliding_window.past_frames"] == "18"
        assert opts["training.prev_seg_last_frame_only"] == "false"
        assert opts["inference.max_cache_segments"] == "null"
        assert opts["dit_weight"] == ("quant" if case.dit_precision == "int8" else "base")
        assert opts["inference.dit_weight_quantization"] == ("int8" if case.dit_precision == "int8" else "none")
        assert opts["inference.kv_cache_quantization"] == ("int8" if case.kv_precision == "int8" else "none")
        assert opts["inference.sparse_attention.enabled"] == opts["model.vae.cutlass_fp8"] == "false"
        assert opts["inference.seg_ar_segment_vae_decode"] == opts["model.vae.stable_prefix_streaming"]
        assert opts["model.vae.vae_precision"] == "bf16"
        assert opts["model.vae.cpu_offload"] == opts["parallelism.text_encoder_cpu_offload"] == "true"
        assert opts["parallelism.dit_cpu_offload_for_decode"] == str(case.dit_cpu == "decode").lower()
        if case.tp > 1:
            assert case.sp == 1 and case.dit_precision == "bf16"
            assert opts["parallelism.dit_cpu_offload"] == "false"
    assert [(c.dit_precision, c.kv_precision) for c in cases[:4]] == [
        ("bf16","bf16"), ("int8","bf16"), ("bf16","int8"), ("int8","int8")]


@pytest.mark.parametrize("opts", [["--case", "9"], ["--case", "32"], ["--case", "69"], ["--case", "33"], ["--case", "36"], ["--suite", "tp", "--case", "1"], ["--bf16", "x", "--int8", "x"],
                                  ["--", "model.vae.cutlass_fp8=true"],
                                  ["--", "inference.kv_cache_quantization=none"]])
def test_rejected(opts):
    with pytest.raises(SystemExit):
        bench3.main(["--dry-run", *opts])


def test_resume_and_report(tmp_path, monkeypatch, capsys):
    root, cfg = tmp_path / "b3", tmp_path / "config.yaml"
    cfg.write_text("name: test")
    base = tmp_path / "distilled" / "base.safetensors"
    w8 = tmp_path / "distilled_int8" / "diffusion_pytorch_model_ema_0_995_int8.safetensors"
    for path in (base, w8):
        path.parent.mkdir()
        path.touch()
    src = tmp_path / "command.json"
    src.write_text(json.dumps(dict(argv=["bash", "scripts/inference/inference_from_config.sh", str(cfg),
                                        f"dit_weight={base}", "inference.prompt=demo.json", "inference.seed=17"])))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    calls = []

    def launch(cmd, env, stdout, **kwargs):
        world = int(cmd[4]) * int(cmd[6])
        assert env["CUDA_VISIBLE_DEVICES"] == ",".join(map(str, range(world)))
        opts = dict(item.split("=", 1) for item in cmd[7:])
        assert len(opts) == len(cmd[7:])
        assert opts["inference.prompt"] == "demo.json" and opts["inference.seed"] == "17"
        assert env["HY_AR_KV_INT8_STORAGE"] == "0"
        folder = Path(opts["inference.save_path"])
        calls.append(folder)
        if len(calls) == 5:
            stdout.write("CUDA out of memory")
            raise subprocess.CalledProcessError(1, cmd)
        quant = opts["inference.dit_weight_quantization"] == "int8"
        assert opts["dit_weight"] == str(w8 if quant else base)
        h, w = json.loads(opts["inference.video_size"])
        data = dict(rollout="seg_ar", height=h, width=w, steps=8, seed=17, num_frames=4,
                    input_boundaries=[0, 4], prompt_sha256="a", video_fps=24,
                    generated_fps=12 if quant else 10, total_seconds=4/(12 if quant else 10),
                    peak_allocated_gib=18 if quant else 23,
                    ranks=[dict(rank=i, sparse_calls=0, ar_chunk_ms=[3]) for i in range(world)],
                    chunks=[dict(segment=0, segment_latents=1, chunk_latents=1, tokens_per_latent=390,
                                 video_tokens=390, q_slots=391, kv_slots=391)])
        (folder / "a.performance.json").write_text(json.dumps(data))
        if opts["inference.kv_cache_quantization"] == "int8":
            for rank in range(world):
                (folder / f"a.kv.rank{rank}.json").write_text(json.dumps(
                    dict(int8_kv=True, kv_storage_format="int8", gpu_kv_storage_bytes=2**30)))

    monkeypatch.setattr(subprocess, "run", launch)
    preview = ["--from-run", str(src), "--dry-run"]
    assert bench3.main(preview) == 0
    assert "[132/132]" in capsys.readouterr().out
    assert bench3.main(preview + ["--suite", "all"]) == 0
    assert "[84/84]" in capsys.readouterr().out
    assert bench3.main(["--speed-only", "--from-run", str(src), "--output", str(root)]) == 1
    assert len(set(calls)) == len(calls) == 44
    assert json.loads((root / "bench3.json").read_text())["suite"] == "full"
    report.export(root)
    out = root / "report"
    rows = list(report.read_csv(out / "results.csv"))
    assert len(rows) == 44 and rows[4]["speed"] == "OOM"
    assert rows[19]["kv_int8_verified_ranks"] == "8" and rows[23]["kv_int8_verified_ranks"] == "8"
    assert rows[2]["kv_int8_verified_ranks"] == "8" and float(rows[2]["max_gpu_kv_storage_gib"]) == 1
    pairs = list(report.read_csv(out / "comparisons.csv"))
    assert len(pairs) == 86
    assert any(p["baseline"] == "37" and p["target"] == "38" and p["status"] == "ok" for p in pairs)
    assert any(p["baseline"] == "59" and p["target"] == "62" and p["status"] == "ok" for p in pairs)
    pair = next(r for r in pairs if r["baseline"] == "1" and r["target"] == "2")
    assert float(pair["speedup"]) == 1.2 and float(pair["delta_gib"]) == -5
    assert all(not r["speedup"] for r in pairs if "5" in (r["baseline"], r["target"]))
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "权重 INT8 / KV BF16" in page and "KV 缓存 BF16 → INT8" in page
    assert bench3.main(["--resume", str(root), "--speed-only"]) == 0
    assert len(calls) == 45 and calls[-1] == calls[4]
    with pytest.raises(SystemExit):
        bench3.main(["--resume", str(root), "--history", "uniform", "--dry-run"])


def test_reuse_multiple_directories(tmp_path, monkeypatch, capsys):
    cfg, weight = tmp_path / "cfg.yaml", tmp_path / "base"
    weight.touch()
    cfg.write_text("""model:
  dit: {master_weight_type: bf16}
  vae: {vae_precision: bf16, deepgemm_fp8: false, cutlass_fp8: false, cute_attention: false, attention_backend: flex}
inference: {torch_compile: false}
""")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    calls = []

    def launch(cmd, **kwargs):
        opts = dict(x.split("=", 1) for x in cmd[7:])
        folder = Path(opts["inference.save_path"])
        calls.append(folder)
        data = dict(rollout="seg_ar", height=704, width=1280, steps=8, seed=int(opts["inference.seed"]),
                    num_frames=4, input_boundaries=[0, 4], prompt_sha256="demo", video_fps=24,
                    generated_fps=10, total_seconds=.4, peak_allocated_gib=23,
                    ranks=[dict(rank=i, sparse_calls=0, ar_chunk_ms=[3]) for i in range(8)],
                    chunks=[dict(segment=0, segment_latents=1, chunk_latents=1, tokens_per_latent=880,
                                 video_tokens=880, q_slots=881, kv_slots=881)])
        (folder / "a.performance.json").write_text(json.dumps(data))

    monkeypatch.setattr(subprocess, "run", launch)
    old, other, root = [tmp_path / x for x in ("old b2", "other", "new")]
    args = ["--config", str(cfg), "--speed-only", "--case", "1"]
    for src, seed in ((old, "17"), (other, "19")):
        assert bench2.main([*args, "--output", str(src), "--seed", seed, "--",
                            "inference.prompt=demo.json", f"dit_weight={weight}"]) == 0
    # Stock Bench2 uses full history. Only a matching custom recent run is reusable.
    check = ["--from-run", str(old), "--case", "1", "--speed-only", "--reuse", str(old), "--dry-run"]
    assert bench3.main(check) == 0
    assert "reused: 0, pending: 1" in capsys.readouterr().out
    for folder in calls:
        file = folder / "command.json"
        record = json.loads(file.read_bytes())
        record["argv"].remove("inference.sliding_window.enabled=false")
        record["argv"].extend(["inference.sliding_window.enabled=true", "inference.sliding_window.sampling=recent",
                               "inference.sliding_window.past_frames=18", "inference.max_cache_segments=null",
                               "training.prev_seg_last_frame_only=false"])
        file.write_text(json.dumps(record))
    original = (calls[0] / "command.json").read_bytes()
    run = ["--from-run", str(old), "--case", "1", "--speed-only", "--output", str(root),
           "--reuse", str(other), "--reuse", str(old), "--reuse", str(old)]
    assert bench3.main([*run, "--dry-run"]) == 0 and not root.exists()
    preview = capsys.readouterr().out
    assert "command or environment mismatch" in preview and "reused: 1, pending: 0" in preview
    for flags in (["--past-frames", "12"], ["--no-warmup"], ["--", "inference.prompt=other.json"]):
        assert bench3.main([*run, "--dry-run", *flags]) == 0
        assert "reused: 0, pending: 1" in capsys.readouterr().out
    assert bench3.main(run) == 0 and len(calls) == 2
    assert (calls[0] / "command.json").read_bytes() == original
    assert bench3.main(["--resume", str(root), "--speed-only"]) == 0 and len(calls) == 2
    report.export(root)
    row, = report.read_csv(root / "report/results.csv")
    assert Path(row["speed_reused_from"]) == calls[0] and row["speed"] == "ok"
    page = (root / "report/index.html").read_text(encoding="utf-8")
    assert "旧结果来源" in page and "复用来源文件夹" in page
    assert row["reuse_sources"] == "old b2（speed）" and row["reuse_sources"] in page
    assert row["reused_phases"] == "speed"
    dest = tmp_path / "resume"
    assert bench3.main(["--from-run", str(root), "--output", str(dest), "--case", "1",
                        "--reuse", str(root), "--speed-only"]) == 0
    assert len(calls) == 2
    (next(root.glob("*/speed/chunks.csv"))).write_text("")
    assert bench3.main(["--resume", str(root), "--reuse", str(old), "--speed-only"]) == 0
    assert len(calls) == 2
    assert len(list(root.glob("*/speed.previous_*"))) == 1

    # A missing rank trace invalidates only operators. Fill it and recheck all three phases.
    speed, = report.read_csv(old / "summary.csv")
    rows = [speed]
    for phase in ("modules", "operators"):
        path = calls[0].parent / phase
        path.mkdir()
        command = json.loads(original)
        command["env"]["HY_GRID_PASS"] = phase
        command["argv"] = [f"inference.profile_memory={str(phase == 'modules').lower()}"
                           if arg.startswith("inference.profile_memory=") else
                           f"inference.save_path={path}" if arg.startswith("inference.save_path=") else arg
                           for arg in command["argv"]]
        (path / "command.json").write_text(json.dumps(command))
        (path / "a.performance.json").write_bytes((calls[0] / "a.performance.json").read_bytes())
        files = ["segments.csv", "chunks.csv"]
        if phase == "modules":
            files += ["rank_timings.md", "rank_stages.csv"]
        else:
            files.append("communication.csv")
            for i in range(8):
                files += [f"traffic.rank{i}.json", f"sample.rank{i}.cpu_self.txt",
                          f"sample.rank{i}.cuda_self.txt", f"sample.rank{i}.chrome_trace.json.gz"]
        for name in files:
            (path / name).write_text("data")
        rows.append(dict(speed, phase=phase, folder=str(path)))
    bench2.write_csv(old / "summary.csv", rows)
    trace = calls[0].parent / "operators/sample.rank7.chrome_trace.json.gz"
    trace.write_bytes(b"")
    resume = ["--resume", str(root), "--reuse", str(old)]
    capsys.readouterr()
    assert bench3.main([*resume, "--dry-run"]) == 0
    preview = capsys.readouterr().out
    assert "Local: 1, reused: 1, pending: 1" in preview and "[1/1]" in preview
    trace.write_bytes(b"data")
    assert bench3.main(resume) == 0 and len(calls) == 2
    assert len(list(report.read_csv(root / "summary.csv"))) == 3
    assert bench3.main(["--resume", str(root)]) == 0 and len(calls) == 2


def test_eight_gpu_ids_and_legacy_report(tmp_path, capsys):
    assert bench3.main(["--case", "68", "--dry-run"]) == 0
    assert "480x832_sp8_tp1" in capsys.readouterr().out
    (tmp_path / "bench3.json").write_text('{"suite":"all"}')
    old = list(bench3.QuantCase.catalog())[32]
    (tmp_path / old.label / "speed").mkdir(parents=True)
    report.export(tmp_path)
    rows = list(report.read_csv(tmp_path / "report/results.csv"))
    assert len(rows) == 29 and rows[16]["id"] == "33" and rows[16]["sp"] == "2"
    assert rows[17]["id"] == "37" and rows[-1]["id"] == "68"


def test_legacy_suite_and_parallel_preview(tmp_path, capsys):
    cfg = tmp_path / "preset.yaml"
    cfg.write_text("name: test")
    (tmp_path / "bench3.json").write_text(json.dumps({"config": str(cfg)}))
    with pytest.raises(SystemExit):
        bench3.main(["--resume", str(tmp_path), "--dry-run"])
    (tmp_path / "bench3.json").write_text(json.dumps({"config": str(cfg), "history": "recent"}))
    assert bench3.main(["--resume", str(tmp_path), "--dry-run"]) == 0
    assert "[84/84]" in capsys.readouterr().out
    assert len(report.load_run(tmp_path)[0]) == 16
    assert bench3.main(["--resume", str(tmp_path), "--suite", "quant", "--dry-run"]) == 0
    assert "[48/48]" in capsys.readouterr().out
    assert bench3.main(["--suite", "parallel", "--dry-run"]) == 0
    assert "[36/36]" in capsys.readouterr().out
    assert bench3.main(["--suite", "tp", "--dry-run"]) == 0
    preview = capsys.readouterr().out
    assert "[24/24]" in preview and "INT8 DiT:" not in preview


def test_resume_legacy_full_grid(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "preset.yaml"
    cfg.write_text("test")
    root = tmp_path / "run"
    for name in ("bf16", "int8"):
        (tmp_path / name).touch()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    launches = []

    def launch(cmd, env, **kwargs):
        path = Path(next(x.split("=", 1)[1] for x in cmd if x.startswith("inference.save_path=")))
        launches.append(path)
        assert "inference.sliding_window.past_frames=12" in cmd
        assert "inference.seed=17" in cmd
        assert int(cmd[6]) == 1 or "inference.dit_weight_quantization=none" in cmd
        files = ["chunks.csv", "segments.csv", "a.performance.json"]
        if path.name == "modules":
            files += ["rank_stages.csv", "rank_timings.md"]
        if path.name == "operators":
            files.append("communication.csv")
            for i in range(int(cmd[4]) * int(cmd[6])):
                files += [f"traffic.rank{i}.json", f"sample.rank{i}.cpu_self.txt",
                          f"sample.rank{i}.cuda_self.txt", f"sample.rank{i}.chrome_trace.json.gz"]
        for name in files:
            (path / name).write_text("test")

    monkeypatch.setattr(subprocess, "run", launch)
    monkeypatch.setattr(bench3, "collect", lambda path, *a: dict(
        seed=17, prompt_sha256="abc", steps=8, frames=120, playback_fps=24, segment_latents="[30]",
        chunk_latents="[30]", actual_hw=path.parent.name.split("_")[0], seconds=10,
        generated_fps=12, peak_allocated_gib=25))
    assert bench3.main(["--suite", "quant", "--config", str(cfg), "--output", str(root),
                        "--bf16", str(tmp_path / "bf16"), "--int8", str(tmp_path / "int8"),
                        "--seed", "17", "--history", "recent", "--past-frames", "12"]) == 0
    manifest = root / "bench3.json"
    saved = json.loads(manifest.read_text())
    assert len(launches) == 48
    assert bench3.main(["--resume", str(root)]) == 0 and len(launches) == 48
    saved.pop("suite")
    manifest.write_text(json.dumps(saved))
    capsys.readouterr()
    resume = ["--resume", str(root)]
    assert bench3.main([*resume, "--dry-run"]) == 0
    preview = capsys.readouterr().out
    assert preview.count("SKIP completed") == 48 and "[36/36]" in preview
    assert json.loads(manifest.read_text()) == saved
    assert bench3.main(resume) == 0
    assert len(set(launches)) == len(launches) == 84
    assert len(report.load_run(root)[0]) == 28
    assert bench3.main(resume) == 0 and len(launches) == 84


@pytest.mark.parametrize("flags", [["--past-frames", "0"], ["--history", "full"], ["--history", "uniform"],
                                   ["--history", "temporal_context"], ["--history", "recent_mix_uniform"],
                                   ["--", "inference.sliding_window.enabled=false"]])
def test_bad_history(flags):
    with pytest.raises(SystemExit):
        bench3.main(["--dry-run", *flags])


def test_archive_report_and_resume(tmp_path, monkeypatch):
    root, cfg, weight = tmp_path / "b3", tmp_path / "test.yaml", tmp_path / "w8"
    cfg.write_text("name: test")
    weight.touch()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    calls = []
    def launch(cmd, env, **kwargs):
        calls.append(cmd)
        assert env["HY_KV_ARCHIVE_DEVICE"] == "cpu"
        assert "inference.sliding_window.past_frames=2" in cmd
        assert "inference.sliding_window.sampling=recent" in cmd
        path = Path(next(x.split("=", 1)[1] for x in cmd if x.startswith("inference.save_path=")))
        for i in range(8):
            (path / f"a.kv.rank{i}.json").write_text(json.dumps(dict(
                history_sampling="recent", history_frame_ids=[0, 29],
                history_total_frames=30, cpu_archive_bytes=2**28, gpu_kv_storage_bytes=2**27)))
        for name in ("chunks.csv", "segments.csv", "a.performance.json"):
            (path / name).write_text("test")
    monkeypatch.setattr(subprocess, "run", launch)
    monkeypatch.setattr(bench3, "collect", lambda *a: dict(
        seed=42, prompt_sha256="abc", steps=8, frames=120, playback_fps=24, segment_latents="[30]",
        chunk_latents="[30]", actual_hw="704x1280", seconds=10, generated_fps=12, peak_allocated_gib=25))
    assert bench3.main(["--case", "6", "--int8", str(weight), "--config", str(cfg), "--output", str(root),
                        "--speed-only", "--history", "recent", "--past-frames", "2"]) == 0
    assert bench3.main(["--resume", str(root), "--speed-only"]) == 0 and len(calls) == 1
    report.export(root)
    row, = report.read_csv(root / "report/results.csv")
    assert row["history"] == "recent" and row["history_verified_ranks"] == "8"
    # Historical archive reports remain readable but cannot be resumed as recent.
    manifest = root / "bench3.json"
    saved = json.loads(manifest.read_bytes())
    saved.update(history="temporal_context", gamma=1.5)
    manifest.write_text(json.dumps(saved))
    with pytest.raises(SystemExit):
        bench3.main(["--resume", str(root), "--dry-run"])
    for audit in root.glob("*/speed/*.kv.rank*.json"):
        audit.write_text(audit.read_text().replace("recent", "temporal_context"))
    report.export(root)
    row, = report.read_csv(root / "report/results.csv")
    assert row["history"] == "temporal_context" and row["history_verified_ranks"] == "8"
    assert row["history_frame_ids"] == "[0, 29]" and float(row["cpu_archive_gib_sum"]) == 2
    assert "历史 KV 采样与归档" in (root / "report/index.html").read_text(encoding="utf-8")
