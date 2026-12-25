"""Eight-GPU dense SegAR weight, KV storage and SP/TP benchmarks."""
import argparse
import csv
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import bench2
from bench2 import complete, save_tables, stream_metrics
from benchmark_5090 import collect

SIGNATURE_KEYS = ("prompt_sha256", "seed", "steps", "frames", "playback_fps", "segment_latents", "chunk_latents")
SAVED_KEYS = ("config", "seed", "tile", "overlap", "no_warmup", "overrides", "case",
              "bf16", "int8", "history", "past_frames", "suite")
OFFLOAD_SUITES = ("dit-off", "all-off", "offload")
FP8_GRIDS = ("benchint8vae", "benchseq")


def offload_matrix(catalog, suite):
    selected = {}
    for c in catalog:
        if c.dit_precision != "int8" or c.dit_cpu == "decode":
            continue
        mode = "phase" if c.dit_cpu == "phase" else ("dit-off" if c.text_cpu else "all-off")
        if suite in ("offload", mode):
            selected[c] = [mode]
    return selected

@dataclass(frozen=True)
class QuantCase(bench2.Case):
    """Test DiT and KV storage independently, using BF16 compute and PixelUMM."""

    benchmark = "bench3"
    suites = ("all", "full", "quant", "tp", "sp-int8", "parallel") + OFFLOAD_SUITES

    dit_precision: str = "bf16"
    kv_precision: str = "bf16"
    history: str = "recent"
    past_frames: int | None = 18
    gamma: float | None = None

    @property
    def label(self):
        return f"{self.base_label}_w-{self.dit_precision}_kv-{self.kv_precision}"

    @property
    def base_label(self):
        return super().label

    @classmethod
    def catalog(cls, tile=0):
        """Stable numbering and legacy report lookup, including retired dit-off and 2/4-GPU IDs."""
        cases = {}
        for (h, w), dit, stream, kv, weights in itertools.product(
                [(720, 1280), (480, 832)], ["phase", "off"], [False, True],
                ["bf16", "int8"], ["bf16", "int8"]):
            case = cls(h, w, tile, stream=stream, dit_cpu=dit, dit_precision=weights, kv_precision=kv)
            cases[case] = ["quant"]
        # Preserve IDs 1..32. Match bench2's decode-only offload and whole-video decode.
        for h, w in ((720, 1280), (480, 832)):
            for kv in ("bf16", "int8"):
                for n in (2, 4, 8):
                    for sp, tp in ((n, 1), (1, n)):
                        cases[cls(h, w, tile, sp=sp, tp=tp, dit_cpu="decode", kv_precision=kv)] = ["tp"]
        # Native TP rejects quantized DiT weights.
        for h, w in ((720, 1280), (480, 832)):
            for kv in ("bf16", "int8"):
                for n in (2, 4, 8):
                    cases[cls(h, w, tile, sp=n, dit_cpu="decode", dit_precision="int8",
                              kv_precision=kv)] = ["sp-int8"]
        # Reuse original W8 DiT-off IDs and append 69..76 without renumbering.
        for c in list(cases):
            if c.dit_precision == "int8" and c.dit_cpu == "off":
                cases[replace(c, text_cpu=False, vae_cpu=False)] = ["all-off"]
        return cases

    @classmethod
    def matrix(cls, suite="all", tile=0):
        if suite == "full":
            return cls.matrix("all", tile) | cls.matrix("dit-off", tile) | cls.matrix("all-off", tile)
        if suite in OFFLOAD_SUITES:
            return offload_matrix(cls.catalog(tile), suite)
        if suite not in cls.suites:
            raise ValueError("Unknown bench3 suite")
        return {c: tags for c, tags in cls.catalog(tile).items()
                if c.dit_cpu != "off" and (c.sp, c.tp) in ((8, 1), (1, 8))
                and (suite == "all" or suite in tags or (suite == "parallel" and "quant" not in tags))}

    @staticmethod
    def prepare(args, cases):
        # Inherited dit_weight is the original BF16 checkpoint. Each case emits
        # exactly one weight override, even when the user supplied --bf16.
        common = []
        for item in args.overrides:
            key, sep, value = item.partition("=")
            if key.lstrip("+") == "dit_weight" and sep:
                args.bf16 = args.bf16 or value
            else:
                common.append(item)
        args.overrides = common
        if args.bf16 and not args.int8 and Path(args.bf16).parent.name == "distilled":
            args.int8 = str(Path(args.bf16).parent.parent / "distilled_int8" /
                            "diffusion_pytorch_model_ema_0_995_int8.safetensors")
        if args.bf16 and args.int8 and Path(args.bf16).expanduser().resolve() == Path(args.int8).expanduser().resolve():
            raise ValueError("BF16 and INT8 require different DiT checkpoints")
        for precision in sorted({c.dit_precision for c in cases}):
            weight = getattr(args, precision)
            if not args.dry_run and (not weight or not Path(weight).expanduser().exists()):
                raise ValueError(f"Missing --{precision} DiT checkpoint: {weight}")
            print(f"{precision.upper()} DiT: {weight or '(not supplied for preview)'}")

    def options(self, args):
        return {
            "inference.sliding_window.enabled": True,
            "inference.sliding_window.sampling": "recent",
            "inference.sliding_window.past_frames": self.past_frames,
            "inference.max_cache_segments": "null",
            "training.prev_seg_last_frame_only": False,
            "dit_weight": getattr(args, self.dit_precision) or f"PREVIEW_{self.dit_precision}",
            "inference.dit_weight_quantization": "int8" if self.dit_precision == "int8" else "none",
            "inference.kv_cache_quantization": "int8" if self.kv_precision == "int8" else "none",
            "model.dit.master_weight_type": "bf16",
            "model.vae.vae_precision": "bf16",
            "model.vae.deepgemm_fp8": False,
            "model.vae.cutlass_fp8": False,
            "model.vae.cute_attention": False,
            "model.vae.attention_backend": "flex",
            "inference.torch_compile": False,
        }


def command(case, phase, path, args):
    options = {
        "inference.video_size": f"[{case.height},{case.width}]",
        "inference.rollout_type": "seg_ar", "inference.inference_chunk_size": 0,
        "inference.pad_segment_to_chunk_size": False,
        "inference.sparse_attention.enabled": False, "inference.sparse_optim.enabled": False,
        "model.dit.seg_ar_attention_backend": "flex",
        "inference.seg_ar_segment_vae_decode": case.stream,
        "model.vae.stable_prefix_streaming": case.stream,
        "model.vae.name": "pixelumm", "model.vae.num_steps": 1, "model.vae.parallel_mode": "window",
        "model.vae.tile_pixels": case.tile, "model.vae.tile_overlap_pixels": args.overlap,
        "parallelism.shard_text_encoder": True, "parallelism.text_encoder_cpu_offload": case.text_cpu,
        "parallelism.dit_cpu_offload": case.dit_cpu == "phase",
        "parallelism.dit_cpu_offload_for_decode": case.dit_cpu == "decode",
        "model.vae.cpu_offload": case.vae_cpu, "parallelism.use_dynamic_ring_attention": False,
        "inference.lora_adapter": "null", "inference.cfg_scale_video": 1.0,
        "inference.camera_cfg_scale": 1.0, "inference.use_dynamic_cfg_scale": False,
        "inference.max_iters": 1, "inference.skip_existing": False,
        "inference.profile_memory": phase == "modules", "inference.save_latents": False,
        "inference.save_path": path, "inference.seed": args.seed,
    }
    options.update(case.options(args))
    protected = set(options) | {"parallelism.sp_size", "parallelism.tp_size", "experiment", "model.vae.triton_fp8"}
    overrides = []
    for item in args.overrides:
        key, sep, _ = item.partition("=")
        key = key.lstrip("+")
        if key == "model.vae.checkpoint" and "model.vae.checkpoint" in options:
            continue  # Only the FP8 case swaps the inherited BF16 decoder checkpoint.
        if key.startswith("inference.sliding_window.") or not sep or not re.fullmatch(r"\w+(?:\.\w+)*", key) or any(
                k == key or k.startswith(key + ".") for k in protected):
            raise ValueError(f"Invalid or controlled Hydra override: {item}")
        overrides.append(item)
    return ["bash", "scripts/inference/inference_from_config.sh", args.config,
            "--sp-size", str(case.sp), "--tp-size", str(case.tp), *overrides,
            *(f"{k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in options.items())]


def reuse_inputs(args):
    src = args.from_run
    previous = {}
    for name in ("benchseq.json", "benchint8vae.json", "benchint8.json", "bench3.json"):
        if not (src / name).is_file():
            continue
        previous = json.loads((src / name).read_text(encoding="utf-8"))
        args.bf16 = args.bf16 or previous.get("bf16")
        args.int8 = args.int8 or previous.get("int8")
        if args.benchmark in FP8_GRIDS:
            args.vae_fp8 = args.vae_fp8 or previous.get("vae_fp8")
        break
    if src.is_dir():
        src = next(iter(sorted(src.rglob("command.json"))), None)
        if not src:
            raise ValueError("No command.json under --from-run")
    argv = json.loads(src.read_text(encoding="utf-8"))["argv"]
    if any(a in argv for a in ("model.vae.deepgemm_fp8=true", "model.vae.triton_fp8=true")):
        if args.benchmark in FP8_GRIDS:
            args.vae_fp8 = args.vae_fp8 or next((a.split("=", 1)[1] for a in argv
                                               if a.startswith("model.vae.checkpoint=")), None)
        argv = [a for a in argv if not a.startswith("model.vae.checkpoint=")]
        argv.extend(a for a in previous.get("overrides", []) if a.startswith("model.vae.checkpoint="))
    if argv[:2] != ["bash", "scripts/inference/inference_from_config.sh"]:
        raise ValueError("Expected an offline benchmark command.json")
    args.config = args.config or argv[2]
    # Reuse input settings only. Never replay a saved command or its environment.
    keep = {"dit_weight", "model.vae.checkpoint", "model.vae.encoder_checkpoint",
            "model.text_encoder.model_name", "inference.prompt", "inference.max_segments",
            "inference.video_length", "inference.video_fps", "inference.infer_steps_video",
            "inference.camera_trajectory"}
    if "inference.dit_weight_quantization=int8" in argv:
        keep.discard("dit_weight")
        args.int8 = args.int8 or next((a.split("=", 1)[1] for a in argv if a.startswith("dit_weight=")), None)
    keep -= {s.split("=", 1)[0].lstrip("+") for s in args.overrides}
    args.overrides = [s for s in argv[3:] if s.split("=", 1)[0].lstrip("+") in keep] + args.overrides
    if args.seed is None:
        args.seed = next((int(s.split("=")[1]) for s in argv if s.startswith("inference.seed=")), None)
    print(f"Inputs from {src}: {args.overrides}")



def reuse_index(directories, root, config):
    """Index only explicitly selected, successful passes. Do not trust CSV folder paths."""
    index = {}
    for src in dict.fromkeys(p.expanduser().resolve() for p in directories):
        if src.is_relative_to(root.resolve()) or root.resolve().is_relative_to(src):
            raise ValueError("Use separate, non-nested directories for --reuse and the destination")
        if not (src / "summary.csv").is_file() or not (src / "preset.yaml").is_file():
            raise ValueError(f"--reuse expects a run directory containing summary.csv and preset.yaml: {src}")
        if (src / "preset.yaml").read_bytes() != Path(config).read_bytes():
            print(f"IGNORE {src}: different preset.yaml")
            continue
        with (src / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
            latest = {(r["case"], r["phase"]): r for r in csv.DictReader(f, strict=True)}
        for key, row in latest.items():
            if None not in row and row.get("status") == "ok":
                index.setdefault(key, []).append((src, row))
    return index


def comparable(record, preset):
    # Bench2 leaves some BF16 options in the preset; Bench3 sets them explicitly.
    argv = record["argv"]
    env = dict(HY_AR_KV_INT8_STORAGE="0", HY_DIT_COMPILE_PREPOST="0", HY_KV_ARCHIVE_DEVICE="cpu")
    env.update(record["env"])
    opts = {}
    for arg in argv[7:]:
        key, sep, value = arg.partition("=")
        if not sep or key in opts:
            raise ValueError("ambiguous override")
        opts[key] = value
    opts.pop("inference.save_path")
    for key in ("model.dit.master_weight_type", "model.vae.vae_precision", "model.vae.deepgemm_fp8",
                "model.vae.cutlass_fp8", "model.vae.cute_attention", "model.vae.attention_backend",
                "inference.torch_compile", "dit_weight"):
        if key not in opts:
            value = preset
            for part in key.split("."):
                value = value.get(part, {}) if isinstance(value, dict) else {}
            if isinstance(value, (str, bool)):
                opts[key] = str(value).lower() if isinstance(value, bool) else value
    return argv[:7], env, opts


def reusable_pass(index, case, phase, record, reference, actual_hw):
    labels = [case.label]
    if case.dit_precision == case.kv_precision == "bf16":
        labels.append(case.base_label)
    world = case.sp * case.tp
    for label in labels:
        for src, row in index.get((label, phase), ()):
            folder = src / label / phase
            try:
                if (folder.resolve() != folder or not complete(folder, phase, world)
                        or any(p.is_symlink() for p in folder.rglob("*"))):
                    raise ValueError("incomplete output")
                old = json.loads((folder / "command.json").read_text(encoding="utf-8"))
                preset = {}
                if label == case.base_label:
                    import yaml
                    try:
                        preset = yaml.safe_load((src / "preset.yaml").read_text(encoding="utf-8"))
                    except yaml.YAMLError as exc:
                        raise ValueError("cannot read preset") from exc
                if comparable(old, preset) != comparable(record, preset):
                    raise ValueError("command or environment mismatch")
                perf = json.loads(next(folder.rglob("*.performance.json")).read_text(encoding="utf-8"))
                signature = tuple(row[k] for k in SIGNATURE_KEYS)
                segments = {c["segment"]: c["segment_latents"] for c in perf["chunks"]}
                measured = tuple(str(perf[k]) for k in ("prompt_sha256", "seed", "steps", "num_frames", "video_fps"))
                measured += (json.dumps(list(segments.values())), json.dumps([c["chunk_latents"] for c in perf["chunks"]]))
                if (not all(signature) or signature != measured or
                        (reference is not None and reference != signature) or
                        row["actual_hw"] != f"{perf['height']}x{perf['width']}" or
                        (actual_hw and actual_hw != row["actual_hw"]) or
                        sorted(r["rank"] for r in perf["ranks"]) != list(range(world)) or
                        perf["rollout"] != "seg_ar" or any(r["sparse_calls"] for r in perf["ranks"])):
                    raise ValueError("input, shape or rank mismatch")
                if phase == "speed" and not (float(row["generated_fps"]) == float(perf["generated_fps"]) > 0
                                             and float(row["seconds"]) == float(perf["total_seconds"]) > 0):
                    raise ValueError("invalid speed")
                return folder, row, signature
            except (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration) as exc:
                print(f"IGNORE {folder}: {exc}")


def archive_attempt(root, path):
    if path.exists():
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Unsafe retry directory: {path}")
        path.rename(path.with_name(path.name + datetime.now().strftime(".previous_%Y%m%d_%H%M%S_%f")))


def copy_pass(root, path, source, record):
    if not path.resolve().is_relative_to(root.resolve()) or path.resolve().is_relative_to(source.resolve()):
        raise ValueError(f"Unsafe reuse destination: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "pass"
        shutil.copytree(source, staged)
        (staged / "command.json").replace(staged / "source_command.json")
        (staged / "command.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        archive_attempt(root, path)
        staged.rename(path)


def restore(args):
    root = args.resume
    if args.benchmark in FP8_GRIDS and not (root / f"{args.benchmark}.json").exists():
        raise ValueError("Use --from-run OLD_DIR --output NEW_DIR for the first run of this benchmark")
    saved = json.loads((root / f"{args.benchmark}.json").read_text(encoding="utf-8"))
    if args.benchmark in FP8_GRIDS:
        backend = saved.get("fp8_backend", "deepgemm")
        if args.fp8_backend and args.fp8_backend != backend:
            raise ValueError("Cannot change FP8 backend on resume. Use --from-run OLD --output NEW.")
        args.fp8_backend = backend
    if args.benchmark in FP8_GRIDS and saved.get("vae_fp8"):
        if args.vae_fp8 and args.vae_fp8 != saved["vae_fp8"]:
            raise ValueError("Cannot change --vae-fp8 during resume")
        args.vae_fp8 = saved["vae_fp8"]
    if saved.get("history") != "recent":
        raise ValueError(f"Bench3 requires recent history. Use --from-run {root} --output NEW_DIR instead of --resume.")
    # Legacy full runs did not record a suite. Let main select today's full matrix.
    new_scope = (args.suite in OFFLOAD_SUITES and args.suite != saved.get("suite")) or args.suite == "full"
    if args.benchmark in FP8_GRIDS and args.suite and args.suite != saved.get("suite"):
        new_scope = True
    if args.benchmark == "benchseq" and args.suite == "all":
        new_scope = True
    for key in SAVED_KEYS + (("short_prompt", "long_prompt") if args.benchmark == "benchseq" else ()):
        if new_scope and key == "case":
            continue
        if key in saved:
            if key not in ("suite", "case") and getattr(args, key) not in (None, [], saved[key]):
                raise ValueError(f"Cannot change {key} during resume")
            if getattr(args, key) in (None, []):
                setattr(args, key, saved[key])
    if (root / "preset.yaml").read_bytes() != Path(args.config).read_bytes():
        raise ValueError("Preset changed since this run. Restore it or start a new output directory.")


def main(argv=None, *, case_type=QuantCase):
    parser = argparse.ArgumentParser(description=__doc__ if case_type is QuantCase else case_type.__doc__)
    parser.add_argument("--history", choices=("recent",), default="recent", help="fixed recent window")
    parser.add_argument("--past-frames", type=int, help="history budget in latent frames (default 18 for windows)")
    parser.add_argument("--bf16", help="BF16 DiT checkpoint, defaults to dit_weight from --from-run")
    parser.add_argument("--int8", help="W8 DiT safetensors or manifest directory")
    parser.add_argument("--case", type=int, help="one case number in the full matrix")
    parser.add_argument("--suite", choices=case_type.suites,
                        help=getattr(case_type, "suite_help", "all keeps the original grid. INT8 opt-ins: "
                                     "dit-off (DiT only), all-off (text, DiT, VAE), offload (phase plus both off modes)"))
    parser.add_argument("--config")
    parser.add_argument("--from-run", type=Path, help="previous grid directory or command.json"
                        + (" (defaults to full: 44 cases including INT8 offload tests)" if case_type is QuantCase else ""))
    if case_type is QuantCase:
        parser.add_argument("--reuse", action="append", type=Path, default=[], metavar="DIR",
                            help="reuse complete matching passes from a bench2/bench3 run (repeatable)")
    else:
        if case_type.benchmark in FP8_GRIDS:
            parser.add_argument("--vae-fp8", help="serialized PixelUMM FP8 file")
            parser.add_argument("--fp8-backend", choices=("triton", "deepgemm"),
                                help="default triton for new runs, preserve saved backend on resume")
        if case_type.benchmark == "benchseq":
            parser.add_argument("--short", "--short-prompt", dest="short_prompt", help="short prompt or input file")
            parser.add_argument("--long", "--long-prompt", dest="long_prompt", help="long prompt or input file")
        parser.set_defaults(reuse=[])
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--output", type=Path)
    dest.add_argument("--resume", type=Path, help="fill new cases and retry failed or incomplete passes in place")
    parser.add_argument("--tile", type=int)
    parser.add_argument("--overlap", type=int)
    parser.add_argument("--seed", type=int)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--profile", action="store_true", help="all three passes (default)")
    modes.add_argument("--speed-only", action="store_true", help="only measure speed")
    parser.add_argument("--no-warmup", action="store_true", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    args.benchmark = case_type.benchmark
    args.save_comparisons = getattr(case_type, "save_comparisons", None)
    try:
        if args.resume:
            if args.from_run or args.overrides:
                parser.error("--resume restores the original inputs. Omit --from-run and Hydra overrides.")
            restore(args)
        elif args.from_run:
            reuse_inputs(args)
            if case_type is QuantCase and args.suite is None:
                args.suite = "full"

        args.tile = args.tile or 0
        args.suite = args.suite or "all"
        args.overlap = 64 if args.overlap is None else args.overlap
        args.no_warmup = bool(args.no_warmup)
        args.config = args.config or "configs/experiment/inference_5090.yaml"
        args.seed = 42 if args.seed is None else args.seed
        if args.past_frames is None:
            args.past_frames = 18
        if args.past_frames < 1:
            parser.error("--past-frames must be positive")
        print(f"History: recent, past_frames={args.past_frames}")
        if args.suite not in case_type.suites:
            parser.error(f"Invalid suite for {args.benchmark}: {args.suite}")
        backend_options = {}
        if args.benchmark in FP8_GRIDS:
            if args.suite == "deepgemm-check":
                if args.fp8_backend == "triton":
                    parser.error("Use --case 3 for a single Triton FP8 run")
                args.fp8_backend = "deepgemm"
            args.fp8_backend = args.fp8_backend or "triton"
            backend_options["backend"] = args.fp8_backend
            print(f"PixelUMM FP8 backend: {args.fp8_backend}")
        cases = case_type.matrix(args.suite, tile=args.tile, **backend_options)
        if args.case is not None:
            full = list(case_type.catalog(args.tile, **backend_options))
            if not 1 <= args.case <= len(full) or full[args.case - 1] not in cases:
                valid = [i for i, c in enumerate(full, 1) if c in cases]
                parser.error(f"Valid --case IDs for {args.suite}: {valid}")
            selected = full[args.case - 1]
            cases = {selected: cases[selected]}
        cases = {replace(c, past_frames=args.past_frames): groups
                 for c, groups in cases.items()}
        case_type.prepare(args, cases)
        if args.overlap < 0 or args.overlap % 32 or any(
                c.tile % 32 or (c.tile and c.tile <= args.overlap) for c in cases):
            parser.error("tile and overlap must be nonnegative multiples of 32, tile=0 or tile>overlap")
        phases = ["speed"] if args.speed_only else ["speed", "modules", "operators"]
        root = args.resume or args.output or Path("output") / datetime.now().strftime(f"{args.benchmark}_%Y%m%d_%H%M%S")
        args.reuse_index = reuse_index(args.reuse, root, args.config)
        jobs = []
        for case, groups in cases.items():
            for phase in phases:
                path = root / case.label / phase
                jobs.append((case, groups, phase, path, command(case, phase, path, args)))
    except (ValueError, OSError, KeyError, IndexError, csv.Error) as exc:
        parser.error(str(exc))
    env = os.environ.copy()
    for key in ("HY_PROFILE_DIR", "HY_INFER_SAVE_FINAL_LATENTS_PATH"):
        env.pop(key, None)
    devices = [d.strip() for d in env.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")]
    required = max(c.sp * c.tp for c in cases)
    if not args.dry_run and (len(set(devices[:required])) != required or "" in devices[:required]):
        parser.error(f"{required} distinct visible GPUs required")
    if not args.dry_run:
        if not Path(args.config).is_file():
            parser.error(f"Missing {args.config}. Specify --config configs/experiment/<preset>.yaml")
        if not args.resume:
            root.mkdir(parents=True, exist_ok=False)
            (root / "preset.yaml").write_bytes(Path(args.config).read_bytes())
    # Concurrent resume commands must not archive another launcher's live output.
    if not args.dry_run and sys.platform.startswith("linux"):
        import fcntl
        with (root / "preset.yaml").open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error(f"Another benchmark process is using {root}")
            return run_jobs(args, parser, root, jobs, devices, env)
    return run_jobs(args, parser, root, jobs, devices, env)


def run_jobs(args, parser, root, jobs, devices, env):
    results, resolutions = {}, {}
    # Only BenchSeq varies the prompt and segment schedule within a run.
    signatures = {}
    if args.resume and (root / "summary.csv").is_file():
        with (root / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
            for old in csv.DictReader(stream):
                results[old["case"], old["phase"]] = old
    if args.reuse or args.suite in OFFLOAD_SUITES or args.benchmark in FP8_GRIDS:
        # A restricted --suite can have no local successes but still share a run with other cases.
        for old in results.values():
            if old.get("status") != "ok" or not all(old.get(k) for k in SIGNATURE_KEYS):
                continue
            sig = tuple(old[k] for k in SIGNATURE_KEYS)
            group = old["sequence"] if args.benchmark == "benchseq" else None
            if signatures.setdefault(group, sig) != sig:
                parser.error("Inconsistent input signatures in destination")
    pending = []
    # Validate all existing jobs before touching a previous attempt.
    for case, groups, phase, path, cmd in jobs:
        world = case.sp * case.tp
        settings = dict(CUDA_VISIBLE_DEVICES=",".join(devices[:world]), HY_GRID_PASS=phase,
                        HY_GRID_WARMUP=str(int(not args.no_warmup)),
                        NCCL_SOCKET_IFNAME=env.get("NCCL_SOCKET_IFNAME", "lo"),
                        NCCL_IB_DISABLE=env.get("NCCL_IB_DISABLE", "1"))
        settings.update(HY_AR_KV_INT8_STORAGE="0", HY_DIT_COMPILE_PREPOST="0", HY_KV_ARCHIVE_DEVICE="cpu")
        record = dict(env=settings, argv=cmd)
        previous = results.get((case.label, phase), {})
        command_file = path / "command.json"
        if command_file.exists():
            stored = json.loads(command_file.read_text(encoding="utf-8"))
            # Relative and absolute spellings of the same resume directory are equivalent.
            stored["argv"] = [f"inference.save_path={path}" if v.startswith("inference.save_path=")
                              else v for v in stored["argv"]]
            if stored != record:
                parser.error(f"Command or GPU settings changed for {path}. Use the original settings.")
            if previous.get("status") == "ok" and complete(path, phase, world):
                sig = tuple(previous[k] for k in SIGNATURE_KEYS)
                if signatures.setdefault(getattr(case, "sequence", None), sig) != sig:
                    parser.error("Inconsistent input signatures in saved results")
                if resolutions.setdefault((case.height, case.width), previous["actual_hw"]) != previous["actual_hw"]:
                    parser.error("Inconsistent resolutions in saved results")
                previous["suite"] = ",".join(groups)
                print(f"SKIP completed {path}", flush=True)
                continue
        pending.append((case, groups, phase, path, cmd, settings))
    manifest = root / f"{args.benchmark}.json"
    if not args.dry_run and not manifest.exists():
        saved = {k: vars(args)[k] for k in SAVED_KEYS}
        if args.benchmark in FP8_GRIDS:
            saved.update(vae_fp8=args.vae_fp8, fp8_backend=args.fp8_backend)
        if args.benchmark == "benchseq":
            saved.update(short_prompt=args.short_prompt, long_prompt=args.long_prompt)
        manifest.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    elif not args.dry_run and args.benchmark in FP8_GRIDS:
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        saved.update(vae_fp8=args.vae_fp8)
        if args.case is None and args.suite in ("all", "offload"):
            saved.update(suite=args.suite, case=None)
        temp = manifest.with_suffix(".json.tmp")
        temp.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        temp.replace(manifest)
    elif not args.dry_run and args.suite in ("all", "full") and args.case is None:
        # Publish the expanded scope for report.py only after validating existing jobs.
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        expand_full = args.suite == "full" and (saved.get("suite") != "full" or saved.get("case") is not None)
        expand_all = args.suite == "all" and saved.get("suite") not in ("all", "full")
        if expand_full or expand_all:
            saved["suite"] = args.suite
            saved["case"] = None
            temp = manifest.with_suffix(".json.tmp")
            temp.write_text(json.dumps(saved, indent=2), encoding="utf-8")
            temp.replace(manifest)
    if args.reuse:
        remaining = []
        for job in pending:
            case, groups, phase, path, cmd, settings = job
            record = dict(env=settings, argv=cmd)
            size = (case.height, case.width)
            match = reusable_pass(args.reuse_index, case, phase, record, signatures.get(None), resolutions.get(size))
            if not match:
                remaining.append(job)
                continue
            source, row, signatures[None] = match
            resolutions[size] = row["actual_hw"]
            print(f"REUSE {source} -> {path}", flush=True)
            if not args.dry_run:
                copy_pass(root, path, source, record)
                imported = dict(row, **asdict(case))
                imported.update(case=case.label, suite=",".join(groups), folder=str(path), reused_from=str(source))
                results[case.label, phase] = imported
                save_tables(root, results)
        print(f"Local: {len(jobs)-len(pending)}, reused: {len(pending)-len(remaining)}, pending: {len(remaining)}")
        pending = remaining
    from wait8 import monitored
    failed_speed = set()
    for i, (case, groups, phase, path, cmd, settings) in monitored(pending, results, dry_run=args.dry_run):
        world = case.sp * case.tp
        key = (case.label, phase)
        print(f"[{i}/{len(pending)}] {path} {','.join(groups)} GPUs={settings['CUDA_VISIBLE_DEVICES']}", flush=True)
        if args.dry_run:
            continue
        if phase == "speed":
            failed_speed.discard(case)
        elif case in failed_speed:
            results[key] = dict(case=case.label, phase=phase, status="skipped", error="speed failed")
            save_tables(root, results)
            continue
        archive_attempt(root, path)
        path.mkdir(parents=True)
        (path / "command.json").write_text(json.dumps(dict(env=settings, argv=cmd), indent=2), encoding="utf-8")
        row = dict(case=case.label, suite=",".join(groups), phase=phase, status="ok",
                   **asdict(case), overlap=args.overlap, folder=str(path))
        log = path / "run.log"
        try:
            with log.open("w") as stream:
                subprocess.run(cmd, env={**env, **settings}, stdout=stream, stderr=subprocess.STDOUT, check=True)
            info = collect(path, phase, "seg_ar", getattr(case, "sparse", False), world)
            signature = tuple(str(info[k]) for k in SIGNATURE_KEYS)
            group = getattr(case, "sequence", None)
            reference = signatures.get(group)
            if reference is not None and reference != signature:
                raise ValueError("Input, seed, steps, frames, fps or segment schedule changed")
            if resolutions.setdefault((case.height, case.width), info["actual_hw"]) != info["actual_hw"]:
                raise ValueError("Actual resolution changed within comparison")
            signatures[group] = signature
            row.update(info)
            if case.stream:
                row.update(stream_metrics(log))
        except (OSError, ValueError, KeyError, RuntimeError, IndexError, ImportError, subprocess.CalledProcessError) as exc:
            if phase == "speed":
                failed_speed.add(case)
            row.update(status="failed", error=str(exc))
            print(f"FAILED: see {log}", file=sys.stderr)
        results[key] = row
        save_tables(root, results)
    if results and not args.dry_run:
        save_tables(root, results)
        if args.save_comparisons:
            args.save_comparisons(root, results)
        print(root / "summary.csv")
    return int(not args.dry_run and any(results[c.label, p]["status"] == "failed" for c, _, p, _, _ in jobs))


if __name__ == "__main__":
    sys.exit(main())
