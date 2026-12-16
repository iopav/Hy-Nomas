import json
import csv
import gzip
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
import torch

import benchmark_5090 as grid


def test_plan(tmp_path):
    args = SimpleNamespace(config="cfg.yaml", seed=42, chunk_size=5, gpus=8,
                           overrides=["inference.prompt=a.json"], passes=["speed", "modules", "operators"])
    jobs = list(grid.plan(args, tmp_path))
    assert len({job[2] for job in jobs}) == 24
    for label, phase, path, mode, sparse, cmd in jobs:
        if sparse and mode == "chunk_ar":
            assert cmd is None
            continue
        assert f"inference.rollout_type={mode}" in cmd
        assert "inference.sparse_attention.enabled=" + str(sparse).lower() in cmd
        assert not any("route_refresh_steps" in arg for arg in cmd)
        assert "inference.profile_memory=" + str(phase == "modules").lower() in cmd
    args.overrides.append("inference.seed=1")
    with pytest.raises(ValueError):
        list(grid.plan(args, tmp_path))


def test_overlap():
    def event(name, t, d):
        return dict(name=name, cat="kernel", ph="X", ts=t, dur=d)
    events = [event("ncclDevKernel", 0, 8000), event("ncclSendRecv", 5000, 5000),
              event("gemm", 7000, 8000)]
    row = grid.communication(events, 3)
    assert (row["nccl_union_ms"], row["overlap_other_kernels_ms"], row["nccl_only_ms"]) == (10, 3, 7)
    assert grid.communication(events[-1:], 0)["nccl_union_ms"] is None


def test_collect(tmp_path):
    p = dict(rollout="chunk_ar", height=704, width=1280, steps=8, seed=42,
             num_frames=41, input_boundaries=[0, 41], prompt_sha256="x", video_fps=24,
             generated_fps=30, total_seconds=41/30, peak_allocated_gib=12,
             ranks=[dict(rank=i, sparse_calls=0, ar_chunk_ms=[100, 128]) for i in range(8)],
             chunks=[dict(segment=0, segment_latents=11, chunk_latents=n, tokens_per_latent=880,
                          video_tokens=n*880, q_slots=n*880+10, kv_slots=9690) for n in (5, 6)])
    (tmp_path / "video.performance.json").write_text(json.dumps(p))
    row = grid.collect(tmp_path, "speed", "chunk_ar", False, 8)
    assert row["actual_hw"] == "704x1280" and row["realtime_ratio"] == 1.25
    assert row["chunk_latents"] == "[5, 6]"
    with pytest.raises(ValueError, match="Sparse"):
        grid.collect(tmp_path, "speed", "chunk_ar", True, 8)


def test_rank_trace(tmp_path):
    from hymm.utils.session_metrics import profile_rank, trace_events
    from hymm.distributed.communications import _record_sp_send
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x = torch.ones((64, 64), device="cuda")
    with profile_rank(tmp_path, 0, x.device):
        _record_sp_send(x, 8)
        _ = x @ x
        torch.cuda.synchronize()
    path = tmp_path / "sample.rank0.chrome_trace.json.gz"
    assert grid.communication(trace_events(path), 0)["kernel_union_ms"] > 0
    assert json.loads((tmp_path / "traffic.rank0.json").read_text()) == dict(
        sp_all_to_all_calls=1, sp_all_to_all_send_bytes=64*64*4*7//8)


def test_serial_grid_with_simulated_ranks(tmp_path, monkeypatch):
    config = tmp_path / "preset.yaml"
    config.write_text("name: test")
    root = tmp_path / "output"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(sys, "argv", ["benchmark_5090.py", "--output", str(root), "--config", str(config),
                                     "--", "inference.prompt=example.json"])
    def launch(cmd, env, **kwargs):
        args = dict(x.split("=", 1) for x in cmd if "=" in x)
        path = Path(args["inference.save_path"])
        mode = args["inference.rollout_type"]
        h, w = json.loads(args["inference.video_size"])
        tpf = (h // 32) * (w // 32)
        ranks = []
        sizes = [10] if mode == "seg_ar" else [5, 5]
        for rank in range(8):
            ranks.append(dict(rank=rank, ar_chunk_ms=[10]*len(sizes),
                              sparse_calls=int(args["inference.sparse_attention.enabled"] == "true")))
            if env["HY_GRID_PASS"] == "modules":
                rows = [dict(stage="denoise", depth=0, wall_seconds=1),
                        dict(stage="sample_end", wall_seconds=2, peak_allocated_bytes=10)]
                (path / f"x.stages.rank{rank}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            if env["HY_GRID_PASS"] == "operators":
                (path / f"traffic.rank{rank}.json").write_text("{}")
                with gzip.open(path / f"sample.rank{rank}.chrome_trace.json.gz", "wt") as out:
                    json.dump(dict(traceEvents=[dict(name="ncclKernel", ph="X", cat="kernel", ts=0, dur=1)]), out)
        info = dict(rollout=mode, height=h//32*32, width=w, steps=8, seed=42, num_frames=40,
                    input_boundaries=[0, 40], prompt_sha256="test", video_fps=24, generated_fps=20,
                    total_seconds=2, peak_allocated_gib=1, ranks=ranks,
                    chunks=[dict(segment=0, segment_latents=10, chunk_latents=n, tokens_per_latent=tpf,
                                 video_tokens=n*tpf, q_slots=n*tpf+10, kv_slots=10*tpf+10) for n in sizes])
        (path / "example.performance.json").write_text(json.dumps(info))
    monkeypatch.setattr(grid.subprocess, "run", launch)
    assert grid.main() == 0
    for name, count in (("summary", 24), ("fps", 8)):
        with (root / f"{name}.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
            assert len(rows) == count
            for row in rows:
                expected = "UNSUPPORTED" if row["case"].endswith("chunk_ar_sparse") else "ok"
                assert row["status"] == expected
    assert len(list(root.rglob("communication.csv"))) == len(list(root.rglob("rank_timings.md"))) == 6
