import csv
import json
from types import SimpleNamespace

import pytest

from hymm.utils.inference_metrics import InferenceMetrics, install_pipeline_stages, stage
from scripts.inference.summarize_rank_timings import read_sample, summarize


def test_pipeline_stages(tmp_path):
    encoder = SimpleNamespace(text2tokens=lambda x: x + 1)
    pipe = SimpleNamespace(text_encoder=encoder, _encode_prompt=lambda x: encoder.text2tokens(x),
                           _decode_latents=lambda x: x)
    install_pipeline_stages(pipe)
    path = tmp_path / "cpu.jsonl"
    with InferenceMetrics("cpu", detailed=True, jsonl=path):
        assert pipe._decode_latents(pipe._encode_prompt(1)) == 2
        with stage("denoise"), stage("flex_attention_call"):
            pass
    result = read_sample(path)
    assert set(result["groups"]) == {"tokenization", "qwen", "vae", "flex_attention_call",
                                     "dit_and_cache_except_flex", "unattributed_and_instrumentation"}
    assert sum(result["groups"].values()) == pytest.approx(result["total"])


def test_eight_ranks(tmp_path):
    for rank in range(8):
        rows = [dict(stage="sample_end", wall_seconds=100),
                dict(stage="flex_attention_call", depth=2, wall_seconds=2),
                dict(stage="cache_attention", depth=1, wall_seconds=3),
                dict(stage="cache_attention", depth=1, wall_seconds=1),
                dict(stage="denoise", depth=0, wall_seconds=5 + rank),
                dict(stage="sample_end", wall_seconds=6 + rank, peak_allocated_bytes=2**30)]
        path = tmp_path / f"video.stages.rank{rank}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    summarize(tmp_path, 8)
    with (tmp_path / "rank_stages.csv").open(encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    for rank in range(8):
        data = {r["stage"]: r for r in rows if int(r["rank"]) == rank}
        assert float(data["denoise"]["exclusive_s"]) == 1 + rank
        assert float(data["cache_attention"]["exclusive_s"]) == 2
        assert sum(float(r["exclusive_pct"]) for r in data.values()) == pytest.approx(100)
    assert "9.5000 | 13.0000 | 7 |" in (tmp_path / "rank_timings.md").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="expected ranks"):
        summarize(tmp_path, 9)


def test_incomplete_or_disabled(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text('{"stage":"sample_end"}\n')
    with pytest.raises(ValueError, match="profile_memory"):
        read_sample(path)
    path.write_text('{"stage":"denoise"}\n')
    with pytest.raises(ValueError, match="incomplete"):
        read_sample(path)
