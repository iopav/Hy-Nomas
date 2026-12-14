#!/usr/bin/env python3
"""Run scripted turns through the native pipeline without a server."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def seconds(value):
    parts = str(value).split(":")
    result = 0.0
    for part in parts:
        result = result * 60 + float(part)
    return result


def turn_span(segment, index, fps):
    start, end = seconds(segment["start_time"]), seconds(segment["end_time"])
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
        raise ValueError(f"Turn {index + 1}: invalid time interval {start} to {end} seconds")
    # Match the offline loader: truncate cumulative boundaries, not durations.
    frames = int(end * fps) - int(start * fps)
    if frames <= 0:
        raise ValueError(f"Turn {index + 1}: {start:g} to {end:g} seconds maps to "
                         f"zero frames at {fps} fps; extend the segment")
    return start, end, frames


def load_session(path, fps):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
        raise ValueError("Input must be a list containing exactly one session object")
    item = data[0]
    if not item.get("subject_list") or not item.get("segments"):
        raise ValueError("Session requires subject_list and nonempty segments")
    previous = 0.0
    for index, segment in enumerate(item["segments"]):
        if segment.get("segment_control", "prompt") != "prompt":
            raise ValueError("This entry point supports text turns only")
        start, end, _ = turn_span(segment, index, fps)
        if abs(start - previous) > 1e-6 or int(start * fps) != int(previous * fps):
            raise ValueError("Segments must form a contiguous increasing timeline starting at zero")
        previous = end
    if item.get("camera_trajectory_spec") or item.get("camera_trajectory"):
        raise ValueError("Camera trajectories are outside this text-session entry point")
    return item


def prepare_turn(item, index, args, builder):
    # Shape ONLY this turn. No future text is passed to the encoder.
    segment = copy.deepcopy(item["segments"][index])
    segment["_segment_idx"] = index
    if index and args.inference.no_desc_long_after_first:
        segment.pop("visual_description_long", None)
    context = {key: copy.deepcopy(value) for key, value in item.items() if key != "segments"}
    prompt, count = builder(
        item=context, segments=[segment], keep_keywords=args.inference.keep_keywords,
        resolve_subject_ids=args.inference.resolve_subject_ids,
        global_only_in_first_segment=False,
        no_desc_long_after_first=args.inference.no_desc_long_after_first,
        normalize_action_timestamp=args.dataset.json_prompt_normalize_action_timestamp,
    )
    if index and args.inference.global_only_in_first_segment:
        prompt = json.dumps({"segments": json.loads(prompt)["segments"]}, ensure_ascii=False)
    if count != 1:
        raise ValueError("Expected exactly one prompt per request")
    start, end, frames = turn_span(segment, index, args.inference.video_fps)
    return prompt, frames, end - start


def wrap_stage(instance, method_name, label):
    from hymm.utils.inference_metrics import stage
    original = getattr(instance, method_name)
    def wrapped(*args, **kwargs):
        with stage(label):
            return original(*args, **kwargs)
    setattr(instance, method_name, wrapped)


def validate_vae_output(pipe):
    """Check before postprocessing can clamp an overflow to a finite pixel."""
    import torch
    from hymm.utils.inference_metrics import stage
    original = pipe._postprocess_vae_video
    def checked(video, **kwargs):
        with stage("vae_output_validation"):
            if not torch.isfinite(video).all().item():
                raise FloatingPointError("NaN or Inf detected in BF16 VAE output before pixel clamping")
        return original(video, **kwargs)
    pipe._postprocess_vae_video = checked


def cache_state(pipe):
    # Scalar metadata only: never retain a second reference to large tensors.
    result = dict(segment_count=pipe._interactive_segment_count,
                  global_frame_counter=pipe.global_frame_counter,
                  valid_tokens=pipe.cache_valid_len, cache_present=pipe.kv_cache is not None)
    if pipe.kv_cache:
        cache = pipe.kv_cache[0]
        result.update(history_frames=cache.get("swa_total_frames"),
                      history_frame_ids=list(cache.get("swa_frame_ids", ())),
                      archive_bytes=sum(c.get("swa_archive_bytes", 0) for c in pipe.kv_cache),
                      kv_storage_dtypes=sorted({str(c[key].dtype) for c in pipe.kv_cache
                                               for key in ("k", "v") if key in c}))
    return result


def run(options, overrides):
    import torch
    from omegaconf import OmegaConf
    from configs.config import parse_args
    from hymm.utils.session_metrics import TurnRecorder, write_json, write_report, export_profile
    from hymm.utils.session_metrics import grouped_wait, timeline_summary, trace_events
    from hymm.utils.inference_metrics import observe_stages, stage
    from hymm.utils.video_output import video_to_uint8_numpy

    output = Path(options.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(mode=options.mode, status="initializing", turns=[],
                  input_sha256=hashlib.sha256(Path(options.input).read_bytes()).hexdigest())
    try:
        saved_argv = sys.argv
        sys.argv = [saved_argv[0], "+experiment=single_gpu_session", *overrides]
        try:
            args = parse_args(mode="inference")
        finally:
            sys.argv = saved_argv
        required = {
            "parallelism.sp_size": 1, "parallelism.tp_size": 1,
            "parallelism.dit_cpu_offload": True, "parallelism.text_encoder_cpu_offload": True,
            "vae.cpu_offload": True, "vae.vae_precision": "bf16",
            "vae.cutlass_fp8": False, "vae.deepgemm_fp8": False,
            "inference.dit_weight_quantization": "int8", "inference.inference_mode": False,
            "inference.rollout_type": "seg_ar", "inference.seg_ar_segment_vae_decode": False,
        }
        for key, value in required.items():
            if OmegaConf.select(args, key) != value:
                raise ValueError(f"Session requires {key}={value}")
        if int(os.environ.get("WORLD_SIZE", "1")) != 1 or not torch.cuda.is_available():
            raise RuntimeError("A single-process CUDA environment is required")
        if not Path(args.dit_weight).is_file() or not Path(args.vae.checkpoint).is_file():
            raise FileNotFoundError("Supply existing dit_weight and model.vae.checkpoint files")
        if os.environ.get("HY_INFER_SAVE_FINAL_LATENTS_PATH"):
            raise ValueError("Unset HY_INFER_SAVE_FINAL_LATENTS_PATH for session timing")
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        item = load_session(options.input, args.inference.video_fps)
        args.inference.save_path = str(output)
        args.inference.prompt = str(Path(options.input).resolve())
        write_json(output / "input.json", [item])
        OmegaConf.save(args, output / "effective_config.yaml")
        report["environment"] = dict(
            torch=torch.__version__, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(device),
            gpu_memory_bytes=torch.cuda.get_device_properties(device).total_memory,
            compile_enabled=bool(args.inference.torch_compile),
            cache_environment={k: os.environ.get(k) for k in
                               ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH")},
            compile_cache_note="Caches are reused; first-turn cross-mode overhead is not a controlled comparison.",
        )
        report["history_policy"] = OmegaConf.to_container(args.inference.sliding_window, resolve=True)
        from hymm.pipeline.causal_ar import CPTCausalInferencePipeline
        from hymm.inference import _build_whole_item_prompts
        from hymm.models.dit.modules.int8_stored_bf16_linear import Int8StoredBF16Linear
        from hymm.models.dit.modules.nomas_compile_prepost import compilation_snapshot, compilation_delta
        import imageio

        torch.set_grad_enabled(False)
        began = time.perf_counter()
        pipe = CPTCausalInferencePipeline(args, device, args.dit_weight)
        torch.cuda.synchronize(device)
        report["model_load_seconds"] = time.perf_counter() - began
        vae_dtypes = sorted({str(p.dtype) for p in pipe.vae.parameters() if p.is_floating_point()})
        quantized_count = sum(isinstance(m, Int8StoredBF16Linear) for m in pipe.transformer.modules())
        offloads = {name: getattr(module, "_model_cpu_offload", None) is not None
                    for name, module in (("qwen", pipe.text_encoder), ("dit", pipe.transformer), ("vae", pipe.vae))}
        report["actual_models"] = dict(vae_parameter_dtypes=vae_dtypes,
                                     int8_linear_count=quantized_count, offload_controllers=offloads)
        if vae_dtypes != ["torch.bfloat16"] or not quantized_count or not all(offloads.values()):
            raise RuntimeError(f"Loaded model configuration mismatch: {report['actual_models']}")
        wrap_stage(pipe, "_encode_prompt", "qwen_text_encoding")
        if hasattr(pipe.text_encoder, "text2tokens"):
            wrap_stage(pipe.text_encoder, "text2tokens", "tokenization")
        wrap_stage(pipe, "_decode_latents", "vae_total")
        validate_vae_output(pipe)
        selected = {int(v) for v in options.profile_turns.split(",") if v.strip()}
        if any(v < 1 for v in selected):
            raise ValueError("--profile-turns uses positive, 1-based turn numbers")
        report["status"] = "running"
        for index in range(len(item["segments"])):
            turn = index + 1
            active_profile = options.mode in ("profile", "timeline") and turn in selected
            recorder = TurnRecorder(options.mode if active_profile else
                                    ("off" if options.mode in ("off", "timeline") else "timing"), device)
            row = dict(turn=turn, status="running", profiler_export_seconds=0.0,
                       wall_seconds=0.0, cache_before=cache_state(pipe), traced=active_profile)
            report["turns"].append(row)
            profiler = None
            if active_profile:
                profiler = torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=True, profile_memory=options.profile_memory,
                    with_stack=options.profile_stack,
                )
                profiler.start()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            compile_before = compilation_snapshot()
            began = time.perf_counter()
            pixels = None
            try:
                with torch.no_grad(), observe_stages(recorder):
                    with stage("input_preparation"):
                        prompt, frames, duration = prepare_turn(item, index, args, _build_whole_item_prompts)
                        row["requested_seconds"] = duration
                    video = pipe.inference(
                        prompts=[prompt], num_frames=frames,
                        height=args.inference.video_size[0], width=args.inference.video_size[1],
                        guidance_scale=args.inference.cfg_scale_video,
                        camera_guidance_scale=args.inference.camera_cfg_scale,
                        num_inference_steps=args.inference.infer_steps_video,
                        flow_shift=args.inference.infer_flow_shift_video, seed=args.inference.seed,
                        negative_prompt=args.inference.neg_prompt, segment_frame_boundaries=[0, frames],
                        segment_has_camera=[False], preserve_kv_cache=True,
                    )
                    with stage("output_transfer_and_conversion"):
                        if not torch.isfinite(video).all().item():
                            raise FloatingPointError("Generated video contains NaN or Inf")
                        pixels = video_to_uint8_numpy(video[0], chunk_frames=args.inference.output_chunk_frames)
                        del video
                        row["output_frames"] = len(pixels)
                        if len(pixels) != frames:
                            raise RuntimeError(f"Requested {frames} frames, received {len(pixels)}")
                    with stage("video_encoding_and_write"):
                        imageio.mimwrite(output / f"turn{turn:03d}.mp4", pixels,
                                        fps=args.inference.video_fps, codec="libx264", pixelformat="yuv420p",
                                        output_params=["-movflags", "+faststart"])
                torch.cuda.synchronize(device)
                row["status"] = "succeeded"
            except BaseException as exc:
                row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                row["wall_seconds"] = time.perf_counter() - began
                row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                row["stage_seconds"] = recorder.totals(row["wall_seconds"])
                row["group_seconds"] = grouped_wait(row["stage_seconds"])
                if row["group_seconds"]:
                    name = next(iter(row["group_seconds"]))
                    row.update(largest_stage=name, largest_stage_percent=
                               100 * row["group_seconds"][name] / row["wall_seconds"])
                if profiler:
                    export_began = time.perf_counter()
                    try:
                        profiler.stop()
                        export_profile(profiler, output, turn)
                        if options.mode == "timeline":
                            path = output / f"turn{turn:03d}.chrome_trace.json.gz"
                            row["timeline"] = timeline_summary(trace_events(path))
                    except Exception as exc:
                        row["profiling_error"] = repr(exc)
                    row["profiler_export_seconds"] = time.perf_counter() - export_began
                row["compilation"] = compilation_delta(compile_before)
                row["cache_after"] = cache_state(pipe)
                with (output / "stages.jsonl").open("a", encoding="utf-8") as stream:
                    for stage_row in recorder.rows:
                        stream.write(json.dumps(dict(turn=turn, **stage_row)) + "\n")
                write_report(output, report)
            row["pixels_sha256"] = hashlib.sha256(pixels.tobytes()).hexdigest()
            del pixels
            if row["cache_after"]["segment_count"] != turn or not row["cache_after"]["cache_present"]:
                raise RuntimeError("Session cache did not survive the turn")
            if row["cache_after"]["global_frame_counter"] <= row["cache_before"]["global_frame_counter"]:
                raise RuntimeError("Session frame position failed to advance")
            write_report(output, report)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        if any(row.get("profiling_error") for row in report["turns"]):
            raise RuntimeError("Generation completed but profiler export failed; inspect report.json")
        report["status"] = "succeeded"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        if report["turns"]:
            report["turns"][-1].update(status="failed", error=report["error"])
        raise
    finally:
        write_report(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True, help="New output directory; existing directories are refused")
    parser.add_argument("--mode", choices=("off", "timing", "profile", "timeline", "compare"), default="compare")
    parser.add_argument("--profile-turns", default="1,2,3")
    parser.add_argument("--profile-memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--profile-stack", action="store_true")
    options, overrides = parser.parse_known_args()
    if any("=" not in arg or arg.startswith("--") for arg in overrides):
        parser.error("Additional arguments must be Hydra key=value overrides")
    if options.mode != "compare":
        run(options, overrides)
        return
    root = Path(options.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    reports = {}
    for mode in ("off", "timing", "profile"):
        command = [sys.executable, str(Path(__file__).resolve()), "--input", options.input,
                   "--output", str(root / mode), "--mode", mode, "--profile-turns", options.profile_turns,
                   "--profile-memory" if options.profile_memory else "--no-profile-memory"]
        if options.profile_stack:
            command.append("--profile-stack")
        result = subprocess.run(command + overrides, check=False)
        path = root / mode / "report.json"
        if path.exists():
            reports[mode] = json.loads(path.read_text(encoding="utf-8"))
        if result.returncode:
            (root / "comparison.json").write_text(json.dumps(dict(status="failed", failed_mode=mode,
                completed_modes=list(reports)), indent=2), encoding="utf-8")
            raise SystemExit(result.returncode)
    rows = []
    for index, baseline in enumerate(reports["off"]["turns"]):
        row = dict(turn=index + 1, off_seconds=baseline["wall_seconds"])
        for mode in ("timing", "profile"):
            measured = reports[mode]["turns"][index]
            row[mode + "_seconds"] = measured["wall_seconds"]
            row[mode + "_observed_change_percent"] = 100 * (measured["wall_seconds"] / baseline["wall_seconds"] - 1)
            row[mode + "_pixels_equal"] = measured["pixels_sha256"] == baseline["pixels_sha256"]
        rows.append(row)
    comparison = dict(status="succeeded", turns=rows,
        note="Observed differences are not causal overhead estimates: new processes reuse compilation caches. "
             "Inspect per-turn compilation metadata; pixel hashes compare decoded uint8 frames, not latent tensors.")
    (root / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    lines = ["# Mode comparison", "", comparison["note"], "",
             "| Turn | Off seconds | Timing seconds | Profile seconds | Timing/profile pixels equal |",
             "|---|---:|---:|---:|---|"]
    for row in rows:
        lines.append(f"| {row['turn']} | {row['off_seconds']:.3f} | {row['timing_seconds']:.3f} | "
                     f"{row['profile_seconds']:.3f} | {row['timing_pixels_equal']}/{row['profile_pixels_equal']} |")
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
