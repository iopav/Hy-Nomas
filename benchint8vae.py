"""Paired SP8 DiT compute experiments on one unchanged group-128 checkpoint."""
from dataclasses import dataclass
import itertools
from pathlib import Path

import bench3
from benchint8 import ComputeCase


def validate_fp8_file(path):
    from hymm.models.vae.pixelumm_decoder.prequantized import is_prequantized_pixelumm
    from safetensors import SafetensorError

    try:
        valid = is_prequantized_pixelumm(path)
    except SafetensorError as exc:
        raise ValueError(f"Cannot read PixelUMM FP8 checkpoint {path}: {exc}") from exc
    if not valid:
        raise ValueError("Expected pixelumm_fp8_bf16_single_v1, not a BF16 file or FP8 sidecar")


@dataclass(frozen=True)
class VaeCase(ComputeCase):
    """480x832 INT8 DiT/KV with resident DiT and CPU-offloaded text encoder."""

    benchmark = "benchint8vae"
    suites = ("all", "offload", "bf16", "fp8", "deepgemm-check")
    suite_help = ("all: BF16 vs serialized FP8 x DiT Group128 off/on. "
                  "offload: repeat with VAE CPU offload on and off. deepgemm-check: one FP8 baseline.")
    vae_format: str = "bf16"

    @property
    def label(self):
        return super().label.replace("_compute-", f"_pixelumm-{self.vae_format}_compute-")

    @classmethod
    def catalog(cls, tile=0, *, backend="deepgemm"):
        cases = {}
        for cpu, fmt, scope in itertools.product(
                (True, False), ("bf16", backend + "-fp8"), ("none", "all_linear")):
            case = cls(480, 832, tile, stream=False, text_cpu=True, dit_cpu="off",
                       vae_cpu=cpu, kv_precision="int8", compute=scope, vae_format=fmt)
            tags = ["offload"]
            if cpu:
                tags.extend(["all", "bf16" if fmt == "bf16" else "fp8"])
                if fmt == "deepgemm-fp8" and scope == "none":
                    tags.append("deepgemm-check")
            cases[case] = tags
        return cases

    @classmethod
    def matrix(cls, suite="all", tile=0, *, backend="deepgemm"):
        if suite not in cls.suites:
            raise ValueError("Unknown BenchINT8VAE suite")
        return {c: tags for c, tags in cls.catalog(tile, backend=backend).items() if suite in tags}

    @staticmethod
    def prepare(args, cases):
        bench3.QuantCase.prepare(args, cases)
        if not any(c.vae_format != "bf16" for c in cases):
            return
        if not args.vae_fp8:
            raise ValueError("Supply --vae-fp8 PATH to the serialized PixelUMM FP8 safetensors file")
        if args.dry_run:
            return
        path = Path(args.vae_fp8)
        if not path.is_file():
            raise ValueError(f"Missing PixelUMM FP8 checkpoint: {path}")
        validate_fp8_file(path)

    def options(self, args):
        opts = super().options(args)
        if self.vae_format != "bf16":
            if self.vae_format == "triton-fp8":
                opts["model.vae.triton_fp8"] = True
            elif self.vae_format == "deepgemm-fp8":
                opts["model.vae.deepgemm_fp8"] = True
            else:
                raise ValueError(f"Unknown PixelUMM backend: {self.vae_format}")
            opts["model.vae.checkpoint"] = args.vae_fp8
        return opts


def main(argv=None):
    return bench3.main(argv, case_type=VaeCase)


if __name__ == "__main__":
    raise SystemExit(main())
