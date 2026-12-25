"""BenchSeq: two prompts x Group128 x KV storage x attention, with resident models."""
from dataclasses import dataclass
import itertools
import json
from pathlib import Path

import bench3
from benchint8vae import VaeCase


@dataclass(frozen=True)
class SequenceCase(VaeCase):
    """Compare Group128, KV storage and sparse attention on short and long inputs."""

    benchmark = "benchseq"
    suites = ("all",)
    suite_help = "All 16 cases at 480x832. Use --case for a single configuration."
    sequence: str = "short"
    sparse: bool = False
    vae_format: str = "deepgemm-fp8"
    save_comparisons = None  # report.py computes all three matched comparisons.

    @property
    def label(self):
        return super().label + f"_seq-{self.sequence}_" + ("sparse" if self.sparse else "dense")

    @classmethod
    def catalog(cls, tile=0, *, backend="deepgemm"):
        return {
            cls(480, 832, tile, text_cpu=False, dit_cpu="off", vae_cpu=False,
                sequence=seq, compute=scope, kv_precision=kv, sparse=sparse,
                vae_format=backend + "-fp8"): ["all"]
            for seq, sparse, kv, scope in itertools.product(
                ("short", "long"), (False, True), ("bf16", "int8"), ("none", "all_linear"))
        }

    @staticmethod
    def prepare(args, cases):
        if args.past_frames != 18:
            raise ValueError("BenchSeq fixes recent history to 18 latent frames")
        prompts = [args.short_prompt, args.long_prompt]
        if not all(p and p.strip() for p in prompts) or prompts[0].strip() == prompts[1].strip():
            raise ValueError("Supply distinct --short and --long prompts or input files")
        for prompt in prompts:
            if not args.dry_run and prompt.lower().endswith((".json", ".txt", ".arrow")):
                if not Path(prompt).is_file():
                    raise ValueError(f"Missing prompt file: {prompt}")
        args.overrides = [arg for arg in args.overrides
                          if arg.partition("=")[0].lstrip("+") != "inference.prompt"]
        VaeCase.prepare(args, cases)

    def options(self, args):
        prompt = args.short_prompt if self.sequence == "short" else args.long_prompt
        return {
            **super().options(args),
            "inference.prompt": json.dumps(prompt, ensure_ascii=False),
            "inference.sparse_attention.enabled": self.sparse,
            "inference.sparse_attention.router_mode": "triton_bf16",
            "inference.sparse_attention.flex_sparse_layout": "compact",
            "inference.sparse_attention.memory_efficient": True,
            "inference.sparse_attention.memory_cache_device": "cuda",
        }


def main(argv=None):
    return bench3.main(argv, case_type=SequenceCase)


if __name__ == "__main__":
    raise SystemExit(main())
