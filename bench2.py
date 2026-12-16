"""Offline dense SegAR tests on one 8-GPU node. Run from the repository root.

python bench2.py --from-run output/grid_YYYYMMDD_HHMMSS
python bench2.py --suite stream --profile -- dit_weight=/path inference.prompt=example.json
"""
import argparse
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
        if suite == group or (suite == "all" and group != "tile"):
            cases.setdefault(case, []).append(group)

    for h, w in [(720, 1280), (480, 832)]:
        for stream in (False, True):
            add("stream", Case(h, w, tile, stream=stream))
        for text, dit, vae in itertools.product((True, False), ("phase", "decode", "off"), (True, False)):
            add("offload", Case(h, w, tile, text_cpu=text, dit_cpu=dit, vae_cpu=vae))
        for n in (2, 4, 8):
            add("tp", Case(h, w, tile, dit_cpu="decode", sp=n))
            add("tp", Case(h, w, tile, dit_cpu="decode", tp=n, sp=1))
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["all", "stream", "offload", "tp", "tile"], default="all",
                        help="all = stream + offload + tp. tile separately sweeps 0/512/256")
    parser.add_argument("--config")
    parser.add_argument("--from-run", type=Path, help="previous grid directory or command.json")
    parser.add_argument("--output", type=Path, default=Path("output") / datetime.now().strftime("bench2_%Y%m%d_%H%M%S"))
    parser.add_argument("--tile", type=int, default=0)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--profile", action="store_true", help="also run separate module and operator passes")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    try:
        if args.from_run:
            reuse_inputs(args)
        args.config = args.config or "configs/experiment/inference_5090.yaml"
        args.seed = args.seed if args.seed is not None else 42
        if args.suite == "tile" and args.tile:
            parser.error("--suite tile uses fixed sizes, omit --tile")
        cases = matrix(args.suite, args.tile)
        if args.overlap < 0 or args.overlap % 32 or any(
                c.tile % 32 or (c.tile and c.tile <= args.overlap) for c in cases):
            parser.error("tile and overlap must be nonnegative multiples of 32, tile=0 or tile>overlap")
        phases = ["speed", "modules", "operators"] if args.profile else ["speed"]
        root = args.output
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
        root.mkdir(parents=True, exist_ok=False)
        (root / "preset.yaml").write_bytes(Path(args.config).read_bytes())
    results, resolutions, reference = [], {}, None
    failed_speed = set()
    for i, (case, groups, phase, path, cmd) in enumerate(jobs, 1):
        world = case.sp * case.tp
        settings = dict(CUDA_VISIBLE_DEVICES=",".join(devices[:world]), HY_GRID_PASS=phase,
                        HY_GRID_WARMUP=str(int(not args.no_warmup)),
                        NCCL_SOCKET_IFNAME=env.get("NCCL_SOCKET_IFNAME", "lo"),
                        NCCL_IB_DISABLE=env.get("NCCL_IB_DISABLE", "1"))
        print(f"[{i}/{len(jobs)}] {path} {','.join(groups)} GPUs={settings['CUDA_VISIBLE_DEVICES']}", flush=True)
        if args.dry_run:
            continue
        if case in failed_speed:
            results.append(dict(case=case.label, phase=phase, status="skipped", error="speed failed"))
            write_csv(root / "summary.csv", results)
            continue
        path.mkdir(parents=True)
        (path / "command.json").write_text(json.dumps(dict(env=settings, argv=cmd), indent=2), encoding="utf-8")
        row = dict(case=case.label, suite=",".join(groups), phase=phase, status="ok",
                   **asdict(case), overlap=args.overlap, folder=str(path))
        log = path / "run.log"
        try:
            with log.open("w") as stream:
                subprocess.run(cmd, env={**env, **settings}, stdout=stream, stderr=subprocess.STDOUT, check=True)
            info = collect(path, phase, "seg_ar", False, world)
            signature = tuple(info[k] for k in ("prompt_sha256", "seed", "steps", "frames",
                                                "playback_fps", "segment_latents", "chunk_latents"))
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
        results.append(row)
        write_csv(root / "summary.csv", results)
        if phase == "speed":
            write_csv(root / "fps.csv", [r for r in results if r["phase"] == "speed"])
    if results:
        print(root / "summary.csv")
    return int(any(row["status"] == "failed" for row in results))


if __name__ == "__main__":
    sys.exit(main())
