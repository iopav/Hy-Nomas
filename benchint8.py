"""Paired SP8 DiT compute experiments on one unchanged group-128 checkpoint."""
from dataclasses import dataclass, replace
import itertools

import bench3
from benchmark_5090 import write_csv


@dataclass(frozen=True)
class ComputeCase(bench3.QuantCase):
    """SP8 W8A16 vs W8A8. quick = 480p whole decode, INT8 KV, three scopes."""

    benchmark = "benchint8"
    suites = ("all", "quick", "phase", "decode", "mlp", "linear") + bench3.OFFLOAD_SUITES
    dit_precision: str = "int8"
    compute: str = "none"

    @property
    def label(self):
        return f"{super().label}_compute-{self.compute}"

    @classmethod
    def catalog(cls, tile=0):
        cases = {}
        for (h, w), (offload, stream), kv in itertools.product(
                [(480, 832), (720, 1280)],
                [("phase", False), ("phase", True), ("decode", False)],
                ["int8", "bf16"]):
            for scope in ("none", "img_mlp", "all_linear"):
                tags = [offload]
                if h == 480 and not stream and offload == "phase" and kv == "int8":
                    tags.append("quick")
                if scope != "all_linear":
                    tags.append("mlp")
                if scope != "img_mlp":
                    tags.append("linear")
                cases[cls(h, w, tile, dit_cpu=offload, stream=stream,
                          kv_precision=kv, compute=scope)] = tags
        phase_cases = [c for c in cases if c.dit_cpu == "phase"]
        for keep in (True, False):
            for c in phase_cases:
                cases[replace(c, dit_cpu="off", text_cpu=keep, vae_cpu=keep)] = [
                    "dit-off" if keep else "all-off"]
        return cases

    @classmethod
    def matrix(cls, suite="all", tile=0):
        if suite in bench3.OFFLOAD_SUITES:
            return bench3.offload_matrix(cls.catalog(tile), suite)
        return {c: tags for c, tags in cls.catalog(tile).items()
                if c.dit_cpu != "off" and (suite == "all" or suite in tags)}

    def options(self, args):
        return {**super().options(args), "inference.dit_w8a8": self.compute}

    @staticmethod
    def save_comparisons(root, results):
        rows = []
        for (name, phase), row in results.items():
            if phase != "speed" or row["status"] != "ok" or row["compute"] == "none":
                continue
            base = name.rsplit("_compute-", 1)[0] + "_compute-none"
            ref = results.get((base, phase))
            if not ref or ref["status"] != "ok":
                continue
            rows.append(dict(case=name, baseline=base, scope=row["compute"],
                             baseline_fps=ref["generated_fps"], fps=row["generated_fps"],
                             speedup=float(ref["seconds"]) / float(row["seconds"]),
                             peak_delta_gib=float(row["peak_allocated_gib"]) -
                                            float(ref["peak_allocated_gib"])))
        write_csv(root / "comparison.csv", rows)


def main(argv=None):
    return bench3.main(argv, case_type=ComputeCase)


if __name__ == "__main__":
    raise SystemExit(main())
