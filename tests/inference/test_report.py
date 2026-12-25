import gzip
import json

import pytest

import bench2
from benchint8 import ComputeCase
from benchint8vae import VaeCase
import report
import quant_kernel_report


def speed(case, fps=12, **values):
    return dict(dict(case=case.label, phase="speed", status="ok", generated_fps=fps,
                     seconds=120 / fps, playback_fps=24, frames=120, actual_hw="704x1280",
                     prompt_sha256="h", seed=42, steps=8, segment_latents="[30]",
                     chunk_latents="[30]", overlap=64, peak_allocated_gib=20), **values)


def results(root, name="results.csv"):
    return list(report.read_csv(root / "report" / name))


def test_benchint8_report(tmp_path):
    manifest = tmp_path / "benchint8.json"
    manifest.write_text('{"suite":"quick","history":"recent","past_frames":18}')
    a, b, c = ComputeCase.matrix("quick")
    bench2.write_csv(tmp_path / "summary.csv", [
        speed(a, actual_hw="480x832"), speed(b, 18, actual_hw="480x832"),
        dict(case=c.label, phase="speed", status="failed", error="CUDA out of memory")])
    report.export(tmp_path)
    assert [r["compute"] for r in results(tmp_path)] == ["none", "img_mlp", "all_linear"]
    ok, failed = results(tmp_path, "comparisons.csv")
    assert ok["baseline_compute"] == "none" and ok["speedup"] == "1.5"
    assert failed["target_compute"] == "all_linear" and not failed["speedup"]
    html = (tmp_path / "report/index.html").read_text(encoding="utf-8")
    assert "BenchINT8" in html and "W8A8 (img_mlp)" in html and "Bench3 ·" not in html
    manifest.write_text('{"suite":"offload"}')
    assert len(report.load_run(tmp_path)[0]) == 72
    manifest.write_text('{"suite":"all"}')
    cases = report.load_run(tmp_path)[0]
    assert len(cases) == 36
    assert sum(base in cases and name.startswith("W8A16") for case in cases
               for name, base in report.comparison_bases(case)) == 24
    manifest.unlink()
    assert report.load_run(tmp_path)[0] == [report.replace(case, history="full", past_frames=None)
                                           for case in (a, b, c)]


def test_reuse_summary():
    row = {p + "_reused_from": f"/data/b2/case1/{p}" for p in report.PHASES}
    assert report.reuse_summary(row) == "b2"
    row["operators_reused_from"] = r"D:\output\b3_old\case1\operators"
    assert report.reuse_summary(row) == "b2（speed, modules） · b3_old（operators）"
    row["operators_reused_from"] = "/other/b2/case1/operators"
    assert report.reuse_summary(row) == "/data/b2（speed, modules） · /other/b2（operators）"
    assert report.reuse_summary({}) == ""


def test_quant_traces(tmp_path, monkeypatch):
    (tmp_path / "benchint8vae.json").write_text('{"suite":"all","history":"recent","past_frames":18}')
    cases = list(VaeCase.matrix())
    bench2.write_csv(tmp_path / "summary.csv", [speed(c) for c in cases])
    folder = tmp_path / cases[-1].label / "operators"
    folder.mkdir(parents=True)
    def trace(rank, names):
        with gzip.open(folder / f"sample.rank{rank}.chrome_trace.json.gz", "wt") as f:
            json.dump(dict(traceEvents=[dict(cat="cpu_op", name="_gemm128", ph="X", dur=10000,
                                             args={"long": "a" * 150000})] +
                           [dict(cat="kernel", name=k, ph="X", dur=v) for k, v in names]), f)
    trace(0, [("_quantize128", 100), ("_gemm128", 200), ("_gemm128", 100),
              ("_dequantize_rows", 50), ("_quantize_rows", 40), ("triton_flex_attention_0", 15)])
    trace(1, [("unrelated", 1000)])
    (folder / "sample.rank2.chrome_trace.json.gz").write_bytes(b"bad")
    report.export(tmp_path)
    rows = results(tmp_path, "kernels.csv")
    assert len(rows) == 32
    first, empty, bad, missing = rows[-8:-4]
    assert first["gemm128_calls"] == "2" and float(first["gemm128_avg_us"]) == 150
    assert float(first["quantize128_pct"]) == 25 and float(first["kv_quant_ms"]) == 0.04
    assert float(first["flex_ms"]) == 0.015
    assert empty["gemm128_calls"] == "0" and not empty["quantize128_pct"]
    assert "无效" in bad["status"] and not bad["gemm128_ms"]
    assert missing["status"] == "无 Trace" and not missing["gemm128_calls"]
    assert float(results(tmp_path)[-1]["mean_gemm128_ms"]) == 0.15
    pairs = results(tmp_path, "comparisons.csv")
    assert sum(r["comparison"] == "PixelUMM BF16 → FP8" for r in pairs) == 2
    assert len(pairs) == 4 and sum(r["comparison"].startswith("W8A16") for r in pairs) == 2
    assert "_gemm128" in (tmp_path / "report/index.html").read_text(encoding="utf-8")
    full = (tmp_path / "report/index.html").read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(report, "case_kernels", lambda *_: pytest.fail("unexpected trace read"))
        report.export(tmp_path, fast=True)
    assert (tmp_path / "report/index.html").read_bytes() == full
    assert "快速报告" in (tmp_path / "report/quick/index.html").read_text(encoding="utf-8")
    calls = []
    original = quant_kernel_report.summarize_trace
    def counted(path):
        calls.append(path.name.split(".")[1])
        return original(path)
    monkeypatch.setattr(quant_kernel_report, "summarize_trace", counted)
    trace(1, [("_gemm128", 1234), ("_quantize128", 42)])
    report.export(tmp_path)
    assert calls == ["rank1", "rank2"]
    assert float(results(tmp_path, "kernels.csv")[-7]["gemm128_ms"]) == 1.234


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


def test_grid_report(tmp_path):
    base = report.GridCase(720, 1280, "seg_ar", False)
    sparse = report.replace(base, sparse=True)
    chunk = report.replace(base, rollout="chunk_ar")
    unsupported = report.replace(chunk, sparse=True)
    rows = [speed(base, segments=1, chunks=1), speed(sparse, 18, segments=1, chunks=1),
            speed(chunk, 9, segments=1, chunks=2, chunk_latents="[15, 15]"),
            dict(case=unsupported.label, phase="speed", status="UNSUPPORTED", reason="cache_txt=True"),
            dict(case="480x832_seg_ar_dense", phase="speed", status="failed", error="CUDA out of memory")]
    for row in rows:
        row.pop("overlap", None)
    for phase in report.PHASES:
        path = tmp_path / base.label / phase
        path.mkdir(parents=True)
        (path / "command.json").write_text(json.dumps({"argv": ["bash", "run", "--sp-size", "8"]}))
        if phase != "speed":
            rows.append(dict(case=base.label, phase=phase, status="ok"))
    bench2.write_csv(tmp_path / base.label / "modules/rank_stages.csv", [
        dict(rank=i, stage="denoise", rank_total_s=10+i, exclusive_s=6+i) for i in range(8)])
    bench2.write_csv(tmp_path / base.label / "operators/communication.csv", [
        dict(rank=i, nccl_kernel_count=2, nccl_union_ms=8+i, nccl_only_ms=3+i,
             overlap_other_kernels_ms=5, nccl_pct_kernel_busy=30) for i in range(8)])
    bench2.write_csv(tmp_path / "summary.csv", rows)
    report.export(tmp_path)
    out = results(tmp_path)
    assert len(out) == 8 and out[0]["module_rank"] == out[0]["nccl_rank"] == "7"
    assert out[3]["speed"] == "UNSUPPORTED" and out[4]["speed"] == "OOM"
    assert out[5]["speed"] == "无记录"
    pairs = results(tmp_path, "comparisons.csv")
    assert len(pairs) == 4 and [float(p["speedup"]) for p in pairs[:2]] == [1.5, .75]
    assert not pairs[2]["speedup"]
    page = (tmp_path / "report/index.html").read_text(encoding="utf-8")
    assert page.count("<template ") == 8 and "逐卡 Top 10" in page and "Rank 7" in page
    assert "SegAR · Sparse" in page and "ChunkAR · Dense" in page and "cache_txt=True" in page


def test_grid_partial_and_comparison_guards(tmp_path):
    base = report.GridCase(720, 1280, "seg_ar", False)
    path = tmp_path / base.label / "speed"
    path.mkdir(parents=True)
    (path / "command.json").write_text('{"argv":["--sp-size","4"]}')
    report.export(tmp_path)
    assert results(tmp_path)[0]["speed"] == "未完成"
    bench2.write_csv(tmp_path / "fps.csv", [
        speed(base), speed(report.replace(base, sparse=True), seed=99),
        speed(report.replace(base, rollout="chunk_ar"), segments=1, chunks=1)])
    report.export(tmp_path)
    assert results(tmp_path)[0]["sp"] == "4"
    pairs = results(tmp_path, "comparisons.csv")
    assert "不一致" in pairs[0]["status"] and "未实际拆块" in pairs[1]["status"]
    assert all(not p["speedup"] for p in pairs)


def test_case_detail(tmp_path):
    a, b = list(bench2.matrix("all", 0))[:2]
    bench2.write_csv(tmp_path / "summary.csv", [
        speed(a, max_q_slots=26656, max_kv_slots=53312),
        dict(case=a.label, phase="operators", status="failed", error="CUDA out of memory"),
        dict(case=b.label, phase="speed", status="failed", error="SIGKILL")])
    folder = tmp_path / a.label / "speed"
    folder.mkdir(parents=True)
    bench2.write_csv(folder / "segments.csv", [dict(segment=0, latents=30, chunks=1)])
    bench2.write_csv(folder / "chunks.csv", [
        dict(segment=0, chunk=0, video_tokens=26400, text_slots=256, valid_text_tokens=120,
             q_slots=26656, valid_q_tokens=26520, kv_slots=26656, rank0_ar_ms=15.12345)])
    op = folder.parent / "operators"
    op.mkdir()
    (op / "sample.rank0.cuda_self.txt").write_text("aten::mm <script>alert(1)</script>")
    report.export(tmp_path)
    page = (tmp_path / "report" / "index.html").read_text(encoding="utf-8")
    assert 'id="case-select"' in page and page.count("<template ") == 2
    first, second = page.split('<template id="case-')[1:]
    assert '<td class="peak">26656</td>' in first and '26520' in first
    assert '15.12345' in first and 'aten::mm &lt;script&gt;' in first
    assert 'OOM' in first and '进程终止' in second and '26520' not in second


def test_profiler_top10(tmp_path):
    headings = ["Name", "Self CPU %", "Self CPU", "CPU total %", "CPU total", "CPU time avg",
                "Self CUDA", "Self CUDA %", "CUDA total", "CUDA time avg", "# of Calls"]
    def line(values):
        return "  ".join(f"{v:>{width}}" for v, width in zip(values, [40] + [12] * 10))
    ruler = line(["-" * 40] + ["-" * 12] * 10)
    lines = [ruler, line(headings), ruler]
    for i in range(1, 13):
        lines.append(line([f"CUDA op {i:02}", "3.1%", "1.2s", "5%", "2s", "1s", f"{i}us",
                           "0.05%", "20us", "10us", "2"]))
    raw = "\n".join(lines + [ruler])
    assert report.operator_rows(raw, "cpu")[0]["cost"] == 1200
    assert report.operator_rows(raw, "cuda")[0]["avg"] == .5
    (tmp_path / "operators").mkdir()
    (tmp_path / "operators/sample.rank1.cuda_self.txt").write_text(raw)
    html = report.rank_top(tmp_path, 1, [dict(rank="1", stage="denoise", exclusive_s="1",
                           calls="5", exclusive_pct="50", inclusive_s="2")],
                           {"nccl_kernel_sum_us": '{"ncclKernel": 2300}', "c10d_calls": '{"send": 7}'},
                           {"timings": {"cache_write": {"peak_allocated_bytes": 2**30,
                                                         "peak_reserved_bytes": 2**31}}})
    ranked, original = html.split("<details>", 1)
    assert "CUDA op 01" not in ranked and "CUDA op 01" in original
    assert ranked.index("CUDA op 12") < ranked.index("CUDA op 03")
    assert "denoise" in ranked and "ncclKernel" in html and "cache_write" in html
    assert "2.3</td>" in html and "send" in html
