"""Offline dense SegAR tests on one 8-GPU node. Run from the repository root.

python bench2.py --from-run output/grid_YYYYMMDD_HHMMSS
python bench2.py --resume output/bench2_YYYYMMDD_HHMMSS
python bench2.py --case 19 --speed-only -- dit_weight=/path inference.prompt=example.json
"""
import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from benchmark_5090 import collect, write_csv


@dataclass(frozen=True)
class Case:
    height: int
    width: int
    tile: int
    stream: bool = False
    text_cpu: bool = True
    dit_cpu: str = "phase"
    vae_cpu: bool = True
    sp: int = 8
    tp: int = 1

    @property
    def label(self):
        return (f"{self.height}x{self.width}_sp{self.sp}_tp{self.tp}_stream{int(self.stream)}"
                f"_text{int(self.text_cpu)}_dit-{self.dit_cpu}_vae{int(self.vae_cpu)}_tile{self.tile}")


def matrix(suite, tile):
    # Share identical baselines across suites, retaining every comparison label.
    cases = {}
    def add(group, case):
        if suite in ("all", group):
            cases.setdefault(case, []).append(group)

    for h, w in [(720, 1280), (480, 832)]:
        for stream in (False, True):
            add("stream", Case(h, w, tile, stream=stream))
        for text, dit, vae in itertools.product((True, False), ("phase", "decode", "off"), (True, False)):
            add("offload", Case(h, w, tile, text_cpu=text, dit_cpu=dit, vae_cpu=vae))
        for n in (2, 4, 8):
            add("tp", Case(h, w, tile, dit_cpu="decode", sp=n))
            add("tp", Case(h, w, tile, dit_cpu="decode", tp=n, sp=1))
    # Append new cases so the original numbers 1..36 keep their meaning.
    for h, w in [(720, 1280), (480, 832)]:
        for size in (0, 512, 256):
            add("tile", Case(h, w, size))
    return cases


def command(case, phase, path, args):
    options = {
        "inference.video_size": f"[{case.height},{case.width}]",
        "inference.rollout_type": "seg_ar", "inference.inference_chunk_size": 0,
        "inference.pad_segment_to_chunk_size": False,
        "inference.sparse_attention.enabled": False, "inference.sparse_optim.enabled": False,
        "inference.sliding_window.enabled": False, "model.dit.seg_ar_attention_backend": "flex",
        "inference.seg_ar_segment_vae_decode": case.stream,
        "model.vae.stable_prefix_streaming": case.stream,
        "model.vae.name": "pixelumm", "model.vae.num_steps": 1, "model.vae.parallel_mode": "window",
        "model.vae.tile_pixels": case.tile, "model.vae.tile_overlap_pixels": args.overlap,
        "parallelism.shard_text_encoder": True, "parallelism.text_encoder_cpu_offload": case.text_cpu,
        "parallelism.dit_cpu_offload": case.dit_cpu == "phase",
        "parallelism.dit_cpu_offload_for_decode": case.dit_cpu == "decode",
        "model.vae.cpu_offload": case.vae_cpu, "parallelism.use_dynamic_ring_attention": False,
        "inference.dit_weight_quantization": "none", "inference.kv_cache_quantization": "none",
        "inference.lora_adapter": "null", "inference.cfg_scale_video": 1.0,
        "inference.camera_cfg_scale": 1.0, "inference.use_dynamic_cfg_scale": False,
        "inference.max_iters": 1, "inference.skip_existing": False,
        "inference.profile_memory": phase == "modules", "inference.save_latents": False,
        "inference.save_path": path, "inference.seed": args.seed,
    }
    protected = set(options) | {"parallelism.sp_size", "parallelism.tp_size", "experiment"}
    for item in args.overrides:
        key, sep, _ = item.partition("=")
        key = key.lstrip("+")
        if not sep or not re.fullmatch(r"\w+(?:\.\w+)*", key) or any(
                k == key or k.startswith(key + ".") for k in protected):
            raise ValueError(f"Invalid or controlled Hydra override: {item}")
    return ["bash", "scripts/inference/inference_from_config.sh", args.config,
            "--sp-size", str(case.sp), "--tp-size", str(case.tp), *args.overrides,
            *(f"{k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in options.items())]


def reuse_inputs(args):
    src = args.from_run
    if src.is_dir():
        src = next(iter(sorted(src.rglob("command.json"))), None)
        if not src:
            raise ValueError("No command.json under --from-run")
    argv = json.loads(src.read_text(encoding="utf-8"))["argv"]
    if argv[:2] != ["bash", "scripts/inference/inference_from_config.sh"]:
        raise ValueError("Expected a benchmark_5090.py command.json")
    args.config = args.config or argv[2]
    # Reuse input settings only. Never replay a saved command or its environment.
    keep = {"dit_weight", "model.vae.checkpoint", "model.vae.encoder_checkpoint",
            "model.text_encoder.model_name", "inference.prompt", "inference.max_segments",
            "inference.video_length", "inference.video_fps", "inference.infer_steps_video",
            "inference.camera_trajectory"}
    keep -= {s.split("=", 1)[0].lstrip("+") for s in args.overrides}
    args.overrides = [s for s in argv[3:] if s.split("=", 1)[0].lstrip("+") in keep] + args.overrides
    if args.seed is None:
        args.seed = next((int(s.split("=")[1]) for s in argv if s.startswith("inference.seed=")), None)
    print(f"Inputs from {src}: {args.overrides}")


def stream_metrics(log):
    metrics = {}
    with log.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            # Later records supersede warmup, including an unavailable first frame.
            for key, marker in [("first_frame_ar_s", "First decoded frame available after"),
                                ("blocking_decode_s", "Blocking segment VAE decode")]:
                if marker in line:
                    match = re.search(marker + r": ([0-9.]+)s", line)
                    metrics[key] = float(match[1]) if match else None
    return metrics


def restore(args):
    """Recover the common inputs, including from pre-resume bench2 runs."""
    root = args.resume
    manifest = root / "bench2.json"
    if manifest.is_file():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
    else:
        first = next(iter(sorted(root.glob("*_dit-*_tile*/speed/command.json"))), None)
        if first is None:
            raise ValueError("Expected a bench2 result directory with bench2.json or speed/command.json")
        record = json.loads(first.read_text(encoding="utf-8"))
        argv = record["argv"]
        start = next((i for i, v in enumerate(argv) if v.startswith("inference.video_size=")), None)
        if not start or argv[:2] != ["bash", "scripts/inference/inference_from_config.sh"]:
            raise ValueError("Unrecognized bench2 command")
        opts = dict(v.split("=", 1) for v in argv[start:])
        saved = dict(config=argv[2], overrides=argv[7:start], seed=int(opts["inference.seed"]),
                     tile=int(opts["model.vae.tile_pixels"]), overlap=int(opts["model.vae.tile_overlap_pixels"]),
                     no_warmup=record["env"]["HY_GRID_WARMUP"] == "0")
        print("Legacy run: defaulting to all suites unless --suite or --case is specified.")
    for key in ("config", "seed", "tile", "overlap", "no_warmup", "overrides", "suite", "case"):
        if key in saved:
            if key not in ("suite", "case") and getattr(args, key) not in (None, [], saved[key]):
                raise ValueError(f"Cannot change {key} during resume")
            if getattr(args, key) in (None, []):
                setattr(args, key, saved[key])
    if (root / "preset.yaml").read_bytes() != Path(args.config).read_bytes():
        raise ValueError("Preset changed since this run. Restore it or start a new output directory.")


def complete(path, phase, world):
    files = ["chunks.csv", "segments.csv"]
    if phase == "modules":
        files += ["rank_stages.csv", "rank_timings.md"]
    if phase == "operators":
        files += ["communication.csv"]
        for rank in range(world):
            files += [f"sample.rank{rank}.{suffix}" for suffix in
                      ("cpu_self.txt", "cuda_self.txt", "chrome_trace.json.gz")]
            files.append(f"traffic.rank{rank}.json")
    perf = list(path.rglob("*.performance.json"))
    return (len(perf) == 1 and perf[0].stat().st_size > 0 and
            all((path / f).is_file() and (path / f).stat().st_size > 0 for f in files))


def save_tables(root, results):
    # Never truncate the last successful checkpoint on interruption.
    rows = list(results.values())
    for name, data in [("summary.csv", rows), ("fps.csv", [r for r in rows if r["phase"] == "speed"])]:
        tmp = root / (name + ".tmp")
        write_csv(tmp, data)
        tmp.replace(root / name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["all", "stream", "offload", "tp", "tile"],
                        help="default: stream + offload + tp + tile (0/512/256)")
    parser.add_argument("--case", type=int, help="one case number in the full matrix")
    parser.add_argument("--config")
    parser.add_argument("--from-run", type=Path, help="previous grid directory or command.json")
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--output", type=Path)
    dest.add_argument("--resume", type=Path, help="reuse a bench2 directory, retry failed or incomplete passes")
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
    try:
        if args.resume:
            if args.from_run or args.overrides:
                parser.error("--resume restores the original inputs. Omit --from-run and Hydra overrides.")
            restore(args)
        elif args.from_run:
            reuse_inputs(args)
        args.suite = args.suite or "all"
        args.tile = args.tile or 0
        args.overlap = 64 if args.overlap is None else args.overlap
        args.no_warmup = bool(args.no_warmup)
        args.config = args.config or "configs/experiment/inference_5090.yaml"
        args.seed = args.seed if args.seed is not None else 42
        if args.suite == "tile" and args.tile:
            parser.error("--suite tile uses fixed sizes, omit --tile")
        cases = matrix(args.suite, args.tile)
        if args.case is not None:
            if args.suite != "all" or not 1 <= args.case <= len(cases):
                parser.error(f"Use --case 1..{len(matrix('all', args.tile))} without --suite")
            selected = list(cases)[args.case - 1]
            cases = {selected: cases[selected]}
        if args.overlap < 0 or args.overlap % 32 or any(
                c.tile % 32 or (c.tile and c.tile <= args.overlap) for c in cases):
            parser.error("tile and overlap must be nonnegative multiples of 32, tile=0 or tile>overlap")
        phases = ["speed"] if args.speed_only else ["speed", "modules", "operators"]
        root = args.resume or args.output or Path("output") / datetime.now().strftime("bench2_%Y%m%d_%H%M%S")
        jobs = []
        for case, groups in cases.items():
            for phase in phases:
                path = root / case.label / phase
                jobs.append((case, groups, phase, path, command(case, phase, path, args)))
    except (ValueError, OSError, KeyError, IndexError) as exc:
        parser.error(str(exc))
    env = os.environ.copy()
    for key in ("HY_PROFILE_DIR", "HY_INFER_SAVE_FINAL_LATENTS_PATH"):
        env.pop(key, None)
    devices = [d.strip() for d in env.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")]
    if not args.dry_run:
        if len(devices) < 8 or len(set(devices[:8])) != 8 or "" in devices[:8]:
            parser.error("Eight distinct visible GPUs required")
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
                parser.error(f"Another bench2 process is using {root}")
            return run_jobs(args, parser, root, jobs, devices, env)
    return run_jobs(args, parser, root, jobs, devices, env)


def run_jobs(args, parser, root, jobs, devices, env):
    results, resolutions, reference = {}, {}, None
    if args.resume and (root / "summary.csv").is_file():
        with (root / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
            for old in csv.DictReader(stream):
                results[old["case"], old["phase"]] = old
    signature_keys = ("prompt_sha256", "seed", "steps", "frames", "playback_fps",
                      "segment_latents", "chunk_latents")
    pending = []
    # Validate all existing jobs before touching a previous attempt.
    for case, groups, phase, path, cmd in jobs:
        world = case.sp * case.tp
        settings = dict(CUDA_VISIBLE_DEVICES=",".join(devices[:world]), HY_GRID_PASS=phase,
                        HY_GRID_WARMUP=str(int(not args.no_warmup)),
                        NCCL_SOCKET_IFNAME=env.get("NCCL_SOCKET_IFNAME", "lo"),
                        NCCL_IB_DISABLE=env.get("NCCL_IB_DISABLE", "1"))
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
                sig = tuple(previous[k] for k in signature_keys)
                if reference is not None and sig != reference:
                    parser.error("Inconsistent input signatures in saved results")
                reference = sig
                if resolutions.setdefault((case.height, case.width), previous["actual_hw"]) != previous["actual_hw"]:
                    parser.error("Inconsistent resolutions in saved results")
                previous["suite"] = ",".join(groups)
                print(f"SKIP completed {path}", flush=True)
                continue
        pending.append((case, groups, phase, path, cmd, settings))
    if not args.dry_run and not (root / "bench2.json").exists():
        saved = {k: vars(args)[k] for k in ("config", "seed", "tile", "overlap", "no_warmup",
                                            "overrides", "suite", "case")}
        (root / "bench2.json").write_text(json.dumps(saved, indent=2), encoding="utf-8")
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
        if path.exists():
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                parser.error(f"Unsafe retry directory: {path}")
            path.rename(path.with_name(phase + datetime.now().strftime(".previous_%Y%m%d_%H%M%S_%f")))
        path.mkdir(parents=True)
        (path / "command.json").write_text(json.dumps(dict(env=settings, argv=cmd), indent=2), encoding="utf-8")
        row = dict(case=case.label, suite=",".join(groups), phase=phase, status="ok",
                   **asdict(case), overlap=args.overlap, folder=str(path))
        log = path / "run.log"
        try:
            with log.open("w") as stream:
                subprocess.run(cmd, env={**env, **settings}, stdout=stream, stderr=subprocess.STDOUT, check=True)
            info = collect(path, phase, "seg_ar", False, world)
            signature = tuple(str(info[k]) for k in signature_keys)
            if reference is not None and reference != signature:
                raise ValueError("Input, seed, steps, frames, fps or segment schedule changed")
            if resolutions.setdefault((case.height, case.width), info["actual_hw"]) != info["actual_hw"]:
                raise ValueError("Actual resolution changed within comparison")
            reference = signature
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
        print(root / "summary.csv")
    return int(not args.dry_run and any(results[c.label, p]["status"] == "failed" for c, _, p, _, _ in jobs))


if __name__ == "__main__":
    sys.exit(main())
