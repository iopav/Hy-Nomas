"""NCU target. Replay selected local GEMMs, never import the distributed launcher."""

import json
from pathlib import Path
import sys


def select_shapes(payload, backend):
    """One high-work shape per recorded part and precision, never guess missing shapes."""
    selected = {}
    for row in payload["shapes"]:
        part, mode = row["part"], row["mode"]
        m, n, k, calls = (row[key] for key in ("m", "n", "k", "calls"))
        if not all(type(v) is int and v > 0 for v in (m, n, k, calls)):
            continue
        if part not in ("DiT", "VAE") or row["input_bytes"] != 2:
            continue
        if mode in ("W8A8", "W8A16"):
            if part != "DiT" or row["weight_bytes"] != 1:
                continue
        elif mode == "FP8":
            if part != "VAE" or backend != "triton-fp8" or n % 128 or k % 128:
                continue
        elif mode != "float" or row["weight_bytes"] != 2:
            continue
        # Reject oversized or corrupted records before allocating even a single tensor.
        if max(m, n, k) > 2**24 or 12 * (m * k + n * k + m * n) > 4 * 2**30:
            continue
        key = (part, mode)
        work = m * n * k * calls
        if work > selected.get(key, (0,))[0]:
            selected[key] = (work, row)
    if not selected:
        raise ValueError("No eligible local linear shapes in modules/shapes.rank0.json")
    return [row for _, row in sorted(selected.values(), key=lambda pair: pair[0], reverse=True)]


def operator(row):
    import torch

    m, n, k, mode = (row[key] for key in ("m", "n", "k", "mode"))
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    if mode in ("W8A8", "W8A16"):
        from hymm.models.dit.modules.int8_stored_bf16_linear import Int8StoredBF16Linear

        layer = Int8StoredBF16Linear(torch.nn.Linear(k, n, bias=False, device="meta"))
        layer.weight_q = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
        layer.weight_scale = torch.full((n, (k + 127) // 128), 0.001, device="cuda", dtype=torch.float32)
        layer.use_w8a8 = mode == "W8A8"
        return lambda: layer(x)
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    if mode == "FP8":
        from hymm.models.vae.pixelumm_decoder.triton_fp8 import TritonFP8Linear

        weight = weight.to(torch.float8_e4m3fn)
        scales = torch.full((n // 128, k // 128), 0.1, device="cuda", dtype=torch.float32)
        return lambda: TritonFP8Linear.linear_op(x, weight, scales)
    return lambda: torch.nn.functional.linear(x, weight)


def main(path):
    import torch

    if torch.cuda.device_count() != 1 or torch.distributed.is_initialized():
        raise RuntimeError("NCU replay needs exactly one GPU and no process group")
    plan = json.loads(path.read_text(encoding="utf-8"))
    shapes = select_shapes(plan, plan["backend"])
    torch.manual_seed(42)
    with torch.inference_mode():
        for row in shapes:
            print("Synthetic linear, no bias:", row, flush=True)
            run = operator(row)
            run()
            torch.cuda.synchronize()
            with torch.cuda.nvtx.range("seq_measure"):
                run()
                torch.cuda.synchronize()
            del run


if __name__ == "__main__":
    main(Path(sys.argv[1]))
