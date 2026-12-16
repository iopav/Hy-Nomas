"""Run from the repository root with python -m scripts.inference.summarize_rank_timings."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import re
from statistics import mean

from hymm.utils.session_metrics import grouped_wait


def read_sample(path):
    # InferenceMetrics appends completed scopes in postorder. A reused temporary
    # path can contain earlier samples. Only use the final, complete one.
    rows = []
    end = None
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if end is not None:
                rows, end = [], None
            if row["stage"] == "sample_end":
                end = row
            else:
                rows.append(row)
    if not end or end.get("error") or any(r.get("error") for r in rows):
        raise ValueError(f"{path}: incomplete or failed sample")
    if not rows:
        raise ValueError(f"{path}: no stages. Run with inference.profile_memory=true")
    children = defaultdict(float)
    exclusive, inclusive, calls = Counter(), Counter(), Counter()
    for row in rows:
        name, depth, elapsed = row["stage"], row["depth"], row["wall_seconds"]
        nested = children.pop(depth + 1, 0.0)
        if depth < 0 or nested > elapsed + 1e-7 or any(d > depth for d in children):
            raise ValueError(f"{path}: inconsistent stage nesting at {name}")
        children[depth] += elapsed
        exclusive[name] += max(0.0, elapsed - nested)
        inclusive[name] += elapsed
        calls[name] += 1
    total = end["wall_seconds"]
    if set(children) != {0} or children[0] > total + 1e-7 or total <= 0:
        raise ValueError(f"{path}: inconsistent sample duration")
    exclusive["unattributed_and_instrumentation"] = max(0.0, total - children[0])
    return dict(total=total, peak=end["peak_allocated_bytes"] / 2**30,
                groups=grouped_wait(exclusive), exclusive=exclusive,
                inclusive=inclusive, calls=calls)


def summarize(root, world_size):
    samples = defaultdict(dict)
    for path in sorted(root.rglob("*.stages.rank*.jsonl")):
        match = re.fullmatch(r"(.+)\.stages\.rank(\d+)\.jsonl", path.name)
        if match:
            sample = str(path.relative_to(root).parent / match[1])
            samples[sample][int(match[2])] = path
    if not samples:
        raise ValueError(f"No *.stages.rank*.jsonl under {root}")
    lines = ["# 逐卡模块耗时", "",
             "单位为秒。模块表扣除了嵌套子阶段，包含同步和等待。缺失标记用 — 表示，不参与均值。",
             "各行最大值可能来自不同卡，不能相加。总耗时取各卡样本耗时最大值，排除加载和 MP4 编码。"]
    details = []
    ranks = range(world_size)
    for sample, paths in samples.items():
        if set(paths) != set(ranks):
            raise ValueError(f"{sample}: expected ranks 0..{world_size-1}, found {sorted(paths)}")
        data = [read_sample(paths[r]) for r in ranks]
        lines.extend(["", f"## {sample}", "",
                      "| 模块 | " + " | ".join(f"rank {r}" for r in ranks) + " | 均值 | 最大 | 最大值所在 rank |",
                      "|---|" + "---:|" * (world_size + 3)])

        def add_row(label, values):
            present = [v for v in values if v is not None]
            peak = max(present)
            cells = [f"{v:.4f}" if v is not None else "—" for v in values]
            lines.append("| " + " | ".join([label, *cells, f"{mean(present):.4f}",
                                           f"{peak:.4f}", str(values.index(peak))]) + " |")

        add_row("样本总耗时", [d["total"] for d in data])
        add_row("峰值已分配显存 (GiB)", [d["peak"] for d in data])
        groups = set().union(*(d["groups"] for d in data))
        for group in sorted(groups, key=lambda g: (-max(d["groups"].get(g, 0) for d in data), g)):
            add_row(group, [d["groups"].get(group) for d in data])
        for rank, d in enumerate(data):
            for stage, seconds in d["exclusive"].items():
                details.append([sample, rank, stage, d["calls"][stage],
                                d["inclusive"].get(stage, ""), seconds, 100 * seconds / d["total"],
                                d["total"], d["peak"]])
    (root / "rank_timings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (root / "rank_stages.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["sample", "rank", "stage", "calls", "inclusive_s", "exclusive_s",
                         "exclusive_pct", "rank_total_s", "rank_peak_allocated_gib"])
        writer.writerows(details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--world-size", type=int, default=8)
    args = parser.parse_args()
    try:
        summarize(args.root, args.world_size)
    except ValueError as error:
        parser.error(str(error))
    print(args.root / "rank_timings.md", args.root / "rank_stages.csv", sep="\n")
