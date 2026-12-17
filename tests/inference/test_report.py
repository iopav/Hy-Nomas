import json

import pytest

import bench2
import report


def speed(case, fps=12, **values):
    return dict(dict(case=case.label, phase="speed", status="ok", generated_fps=fps,
                     seconds=120 / fps, playback_fps=24, frames=120, actual_hw="704x1280",
                     prompt_sha256="h", seed=42, steps=8, segment_latents="[30]",
                     chunk_latents="[30]", overlap=64, peak_allocated_gib=20), **values)


def results(root, name="results.csv"):
    return list(report.read_csv(root / "report" / name))


def test_partial_run(tmp_path):
    a, b, c = list(bench2.matrix("all", 0))[:3]
    (tmp_path / "bench2.json").write_text('{"suite":"all"}')
    bench2.write_csv(tmp_path / "summary.csv", [
        speed(a), speed(b, 18, peak_allocated_gib=18, first_frame_ar_s=2),
        dict(case=b.label, phase="operators", status="failed", error="exit code 1"),
        dict(case=c.label, phase="speed", status="failed", error="SIGKILL"),
        dict(case=c.label, phase="modules", status="skipped", error="speed failed")])
    log = tmp_path / b.label / "operators" / "run.log"
    log.parent.mkdir(parents=True)
    log.write_text("torch.OutOfMemoryError: CUDA out of memory <script>bad</script>")
    (tmp_path / c.label / "operators").mkdir(parents=True)
    report.export(tmp_path)
    rows = results(tmp_path)
    assert len(rows) == 40 and rows[18]["id"] == "19"
    assert rows[1]["operators"] == "OOM" and rows[1]["generated_fps"] == "18.0"
    assert rows[2]["speed"] == "进程终止" and not rows[2]["generated_fps"]
    assert rows[2]["modules"] == "skipped" and rows[2]["operators"] == "未完成"
    assert rows[3]["speed"] == "无记录"
    pair = results(tmp_path, "comparisons.csv")[0]
    assert float(pair["speedup"]) == 1.5 and float(pair["delta_gib"]) == -2
    html = (tmp_path / "report" / "index.html").read_text(encoding="utf-8")
    assert "<script>bad" not in html and "18.00 FPS" in html


def test_legacy_input_mismatch(tmp_path):
    a, b = list(bench2.matrix("all", 0))[:2]
    bench2.write_csv(tmp_path / "fps.csv", [speed(a), speed(b, seed=55)])
    report.export(tmp_path)
    assert len(results(tmp_path)) == 2
    assert not results(tmp_path, "comparisons.csv")[0]["speedup"]


def test_rank_aggregation_and_missing_rank(tmp_path):
    case = list(bench2.matrix("all", 0))[13]
    (tmp_path / "bench2.json").write_text(json.dumps({"case": 14}))
    bench2.write_csv(tmp_path / "summary.csv", [speed(case)] + [
        dict(case=case.label, phase=p, status="ok") for p in ("modules", "operators")])
    mod = tmp_path / case.label / "modules"
    op = tmp_path / case.label / "operators"
    mod.mkdir(parents=True)
    op.mkdir(parents=True)
    bench2.write_csv(mod / "rank_stages.csv", [
        dict(rank=i, stage="denoise", rank_total_s=10+i, exclusive_s=6+i) for i in range(2)])
    comm = [dict(rank=i, nccl_kernel_count=10, nccl_union_ms=8+i,
                 nccl_only_ms=3+i, overlap_other_kernels_ms=5, nccl_pct_kernel_busy=30,
                 sp_all_to_all_send_bytes=2**30) for i in range(2)]
    bench2.write_csv(op / "communication.csv", comm)
    report.export(tmp_path)
    row, = results(tmp_path)
    assert row["module_rank"] == "1" and float(row["dit_cache_s"]) == 7
    assert float(row["avg_nccl_union_ms"]) == 8.5 and float(row["nccl_only_max_ms"]) == 4
    assert float(row["avg_sp_send_gib"]) == 1
    bench2.write_csv(op / "communication.csv", comm[:1])
    report.export(tmp_path)
    row, = results(tmp_path)
    assert row["operators"] == "缺损" and row["speed"] == "ok"


def test_all_failed(tmp_path):
    case = list(bench2.matrix("all", 0))[0]
    bench2.write_csv(tmp_path / "summary.csv", [
        dict(case=case.label, phase="speed", status="failed", error="CUDA out of memory")])
    report.export(tmp_path)
    row, = results(tmp_path)
    assert row["speed"] == "OOM" and not row["generated_fps"]
    assert results(tmp_path, "comparisons.csv") == []


def test_wrong_directory(tmp_path):
    with pytest.raises(ValueError):
        report.export(tmp_path)
