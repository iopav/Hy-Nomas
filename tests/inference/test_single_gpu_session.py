"""CPU checks for session timing, continuation inputs and failure accounting."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("session_cli", ROOT / "scripts/inference/run_single_gpu_session.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def test_timeline_and_frame_validation(tmp_path):
    source = ROOT / "scripts/inference/examples/session_three_turns.json"
    item = cli.load_session(source, 24)
    assert len(item["segments"]) == 3
    item["segments"][1]["start_time"] = "00:06.000"
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps([item]))
    with pytest.raises(ValueError, match="contiguous"):
        cli.load_session(path, 24)


def test_fractional_benchmark_and_shared_boundaries():
    item = cli.load_session(ROOT / "perf_bench/test_prompt.json", 24)
    counts = [cli.turn_span(s, i, 24)[2] for i, s in enumerate(item["segments"])]
    assert counts[-1] == 168 and sum(counts) == 1608
    spans = [(0, 1.03), (1.03, 2.06), (2.06, 3)]
    assert [cli.turn_span(dict(start_time=a, end_time=b), i, 24)[2]
            for i, (a, b) in enumerate(spans)] == [24, 25, 23]
    with pytest.raises(ValueError, match="Turn 2: .*zero frames at 24 fps"):
        cli.turn_span(dict(start_time=1, end_time=1.01), 1, 24)


def test_future_turns_not_shaped_or_encoded():
    item = cli.load_session(ROOT / "scripts/inference/examples/session_three_turns.json", 24)
    args = SimpleNamespace(inference=SimpleNamespace(no_desc_long_after_first=True,
        global_only_in_first_segment=True, keep_keywords=[], resolve_subject_ids=False, video_fps=24),
        dataset=SimpleNamespace(json_prompt_normalize_action_timestamp=True))
    seen = []
    def builder(**kw):
        seen.append(kw)
        return json.dumps(dict(kw["item"], segments=kw["segments"])), 1
    prompt, frames, duration = cli.prepare_turn(item, 1, args, builder)
    assert frames == 120 and duration == 5
    assert len(seen[0]["segments"]) == 1
    assert "segments" not in seen[0]["item"]
    assert list(json.loads(prompt)) == ["segments"]
    assert "sits down" not in prompt
    assert "description_change" in prompt


def test_exclusive_timing_and_exception():
    from hymm.utils.session_metrics import TurnRecorder
    now = [0.0]
    recorder = TurnRecorder("timing", "cpu", clock=lambda: now[0], synchronize=lambda: None)
    with pytest.raises(RuntimeError):
        with recorder.stage("outer"):
            now[0] += 2
            with recorder.stage("transfer"):
                now[0] += 3
            now[0] += 1
            raise RuntimeError("failure")
    assert recorder.totals(7) == {"transfer": 3, "outer": 3, "unattributed_and_instrumentation": 1}
    assert recorder.rows[-1]["error"] == "RuntimeError"
    assert not recorder.stack


def test_observer_restored_and_off_does_not_sync():
    from hymm.utils.inference_metrics import observe_stages, stage, _STAGE_OBSERVER
    from hymm.utils.session_metrics import TurnRecorder
    recorder = TurnRecorder("off", "cpu", synchronize=lambda: pytest.fail("unexpected sync"))
    with observe_stages(recorder):
        with stage("noop"):
            pass
    assert _STAGE_OBSERVER.get() is None
    assert recorder.totals(2) == {}


def test_legacy_metrics_and_observer_exception_restoration():
    from hymm.utils.inference_metrics import InferenceMetrics, observe_stages, stage, _STAGE_OBSERVER
    from hymm.utils.session_metrics import TurnRecorder
    recorder = TurnRecorder("timing", "cpu", synchronize=lambda: None)
    with pytest.raises(ValueError):
        with observe_stages(recorder), stage("failing"):
            raise ValueError("injected")
    assert _STAGE_OBSERVER.get() is None
    with InferenceMetrics("cpu", detailed=True) as legacy:
        with stage("legacy"):
            pass
    assert legacy.summary()["timings"]["legacy"]["calls"] == 1


def test_report_supports_load_failure(tmp_path):
    from hymm.utils.session_metrics import write_report
    write_report(tmp_path, dict(mode="timing", status="failed", turns=[], error="load failed"))
    assert "load failed" in (tmp_path / "report.md").read_text()


def test_vae_overflow_checked_before_clamp():
    import torch
    pipe = SimpleNamespace(_postprocess_vae_video=lambda video, **kw: video.clamp(0, 1))
    cli.validate_vae_output(pipe)
    with pytest.raises(FloatingPointError, match="before pixel clamping"):
        pipe._postprocess_vae_video(torch.tensor([float("inf")]))


def test_session_preset_resolves_required_overrides():
    import yaml
    def resolve(name):
        value = yaml.safe_load((ROOT / "configs" / (name + ".yaml")).read_text())
        parents = value.pop("defaults", [])
        result = {}
        def merge(base, update):
            for key, item in update.items():
                if isinstance(item, dict):
                    merge(base.setdefault(key, {}), item)
                else:
                    base[key] = item
        for parent in parents:
            if parent != "_self_":
                merge(result, resolve(parent.lstrip("/")))
        merge(result, value)
        return result
    cfg = resolve("experiment/single_gpu_session")
    assert cfg["parallelism"]["sp_size"] == cfg["parallelism"]["tp_size"] == 1
    assert cfg["model"]["vae"]["vae_precision"] == "bf16"
    assert cfg["model"]["vae"]["cutlass_fp8"] is False
    assert cfg["model"]["vae"]["deepgemm_fp8"] is False
    assert cfg["inference"]["inference_mode"] is False
    assert cfg["inference"]["dit_weight_quantization"] == "int8"
    assert cfg["inference"]["kv_cache_quantization"] == "int8"


def test_native_cuda_profiler_export(tmp_path):
    import gzip
    import torch
    from hymm.utils.session_metrics import TurnRecorder, export_profile
    if not torch.cuda.is_available():
        pytest.skip("CUDA smoke requires an available GPU")
    device = torch.device("cuda:0")
    x = torch.ones(64, 64, device=device)
    torch.cuda.synchronize(device)
    recorder = TurnRecorder("profile", device)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA],
                                record_shapes=True, profile_memory=True) as profiler:
        with recorder.stage("cuda_smoke"):
            result = x @ x
        assert result[0, 0].item() == 64
    export_profile(profiler, tmp_path, 1)
    with gzip.open(tmp_path / "turn001.chrome_trace.json.gz", "rt", encoding="utf-8") as stream:
        trace = json.load(stream)
    assert any(event.get("name") == "cuda_smoke" for event in trace["traceEvents"])
    assert any(event.get("cat") == "kernel" for event in trace["traceEvents"])
    assert (tmp_path / "turn001.cuda_self.txt").stat().st_size > 0
    from hymm.utils.session_metrics import timeline_summary, trace_events
    summary = timeline_summary(trace_events(tmp_path / "turn001.chrome_trace.json.gz"))
    assert summary["activity_union_ms"]["kernel"] > 0
    print(summary)


def test_wait_groups_and_overlapping_gpu_activity():
    from hymm.utils.session_metrics import grouped_wait, timeline_summary, TurnRecorder
    recorder = TurnRecorder("timeline", "cpu", synchronize=lambda: pytest.fail("extra sync"))
    with recorder.stage("flex_attention_call"):
        pass
    assert not recorder.totals(1)
    groups = grouped_wait(dict(te_H2D=2, dit_D2H=3, text_encode=4, qwen_text_encoding=2,
                               flex_attention_call=3, denoise=4))
    assert groups["qwen"] == 6 and groups["model_and_kv_transfers"] == 5
    assert sum(groups.values()) == 18
    data = [dict(ph="X", cat=cat, name=name, ts=ts, dur=dur, args={"correlation": 42})
            for cat, name, ts, dur in [("kernel", "k", 12, 10), ("gpu_memcpy", "copy", 15, 12),
                                       ("cuda_runtime", "cudaLaunchKernel", 0, 2)]]
    result = timeline_summary(iter(data))
    assert result["activity_union_ms"]["device_activity"] == .015
    assert result["launch_return_to_kernel_start_p95_us"] == 10


@pytest.mark.parametrize("fail_turn", [None, 2])
def test_runner_continuation_and_partial_failure(monkeypatch, tmp_path, fail_turn, request):
    """Run the complete orchestration with CPU-only fake models and writer."""
    import sys
    import torch
    from types import ModuleType
    from hymm.utils.inference_metrics import stage
    def module(name, **attributes):
        obj = ModuleType(name)
        obj.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, obj)

    dit = tmp_path / "dit.safetensors"
    vae = tmp_path / "vae.safetensors"
    dit.touch()
    vae.touch()
    args = SimpleNamespace(
        dit_weight=str(dit),
        parallelism=SimpleNamespace(sp_size=1, tp_size=1, dit_cpu_offload=True, text_encoder_cpu_offload=True),
        vae=SimpleNamespace(checkpoint=str(vae), cpu_offload=True, vae_precision="bf16", cutlass_fp8=False, deepgemm_fp8=False),
        dataset=SimpleNamespace(json_prompt_normalize_action_timestamp=True),
        inference=SimpleNamespace(dit_weight_quantization="int8", inference_mode=False,
            rollout_type="seg_ar", seg_ar_segment_vae_decode=False, video_fps=24, torch_compile=False,
            sliding_window={"enabled": True}, no_desc_long_after_first=True, keep_keywords=[],
            resolve_subject_ids=False, global_only_in_first_segment=True, video_size=[2, 2],
            cfg_scale_video=1, camera_cfg_scale=1, infer_steps_video=1, infer_flow_shift_video=5,
            seed=42, neg_prompt="", output_chunk_frames=8),
    )
    def select(obj, path):
        for key in path.split("."):
            obj = getattr(obj, key)
        return obj
    module("omegaconf", OmegaConf=SimpleNamespace(select=select,
        save=lambda cfg, path: Path(path).write_text("test-config"), to_container=lambda obj, **kw: obj))
    module("configs.config", parse_args=lambda **kw: args)
    module("hymm.models.dit.modules.nomas_compile_prepost", compilation_snapshot=lambda: {},
           compilation_delta=lambda before: {"compiler_invoked": False})
    class FakeInt8(torch.nn.Module):
        pass
    module("hymm.models.dit.modules.int8_stored_bf16_linear", Int8StoredBF16Linear=FakeInt8)
    instances = []
    class Pipeline:
        def __init__(self, *unused):
            self.vae = torch.nn.Linear(1, 1).bfloat16()
            self.text_encoder = torch.nn.Linear(1, 1)
            self.transformer = FakeInt8()
            for model in (self.vae, self.text_encoder, self.transformer):
                model._model_cpu_offload = object()
            self._interactive_segment_count = self.global_frame_counter = self.cache_valid_len = 0
            self.kv_cache = None
            self.prompts = []
            instances.append(self)
        def _encode_prompt(self, prompt):
            self.prompts.append(prompt)
        def _postprocess_vae_video(self, video):
            return video
        def _decode_latents(self, frames):
            return self._postprocess_vae_video(torch.zeros(1, 3, frames, 2, 2))
        def inference(self, **kw):
            assert kw["preserve_kv_cache"] is True
            assert len(kw["prompts"]) == 1
            self._encode_prompt(kw["prompts"][0])
            with stage("denoise"):
                if len(self.prompts) == fail_turn:
                    raise RuntimeError("injected generation failure")
            self._interactive_segment_count += 1
            self.global_frame_counter += 30
            self.cache_valid_len += 10
            self.kv_cache = [{}]
            return self._decode_latents(kw["num_frames"])
    module("hymm.pipeline.causal_ar", CPTCausalInferencePipeline=Pipeline)
    def builder(**kw):
        return json.dumps(dict(kw["item"], segments=kw["segments"])), 1
    module("hymm.inference", _build_whole_item_prompts=builder)
    module("hymm.utils.video_output", video_to_uint8_numpy=lambda t, **kw:
           t.permute(1, 2, 3, 0).to(torch.uint8).numpy())
    module("imageio", mimwrite=lambda path, *a, **kw: Path(path).write_bytes(b"fake-video"))
    previous_grad = torch.is_grad_enabled()
    request.addfinalizer(lambda: torch.set_grad_enabled(previous_grad))
    for name in ("set_device", "synchronize", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda *a: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "fake")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=1024))
    for name in ("max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda device: 0)
    output = tmp_path / "result"
    options = SimpleNamespace(input=str(ROOT / "scripts/inference/examples/session_three_turns.json"),
        output=str(output), mode="timing", profile_turns="1,2,3", profile_memory=False, profile_stack=False)
    if fail_turn:
        with pytest.raises(RuntimeError, match="injected"):
            cli.run(options, [])
    else:
        cli.run(options, [])
    report = json.loads((output / "report.json").read_text())
    assert len(instances) == 1
    assert len(report["turns"]) == (fail_turn or 3)
    assert report["status"] == ("failed" if fail_turn else "succeeded")
    assert (output / "turn001.mp4").exists()
    assert len(instances[0].prompts) == (fail_turn or 3)
    if fail_turn:
        assert report["turns"][-1]["status"] == "failed"
        assert not (output / "turn003.mp4").exists()
    else:
        assert [r["cache_after"]["segment_count"] for r in report["turns"]] == [1, 2, 3]
        assert all(r["output_frames"] == 120 for r in report["turns"])
        assert all("qwen_text_encoding" in r["stage_seconds"] for r in report["turns"])
