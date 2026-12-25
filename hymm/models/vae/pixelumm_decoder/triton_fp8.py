"""PixelUMM specialization of vLLM's w8a8_triton_block_scaled_mm algorithm.

Reference: vLLM v0.15.1 (Apache-2.0), vllm/model_executor/layers/quantization/
utils/fp8_utils.py. Fixed 128x128 contiguous weights, no vLLM runtime, no
UE8M0 conversion. Activations use one FP32 scale per row per 128 columns.
"""
import torch
import triton
import triton.language as tl

from .fp8 import FP8Linear


@triton.jit
def _vae_fp8_quantize(X, Q, S):
    group = tl.program_id(0).to(tl.int64)
    offsets = group * 128 + tl.arange(0, 128)
    values = tl.load(X + offsets).to(tl.float32)
    peak = tl.maximum(tl.max(tl.abs(values), axis=0), 1e-4)
    scale = peak / 448.0
    tl.store(Q + offsets, tl.clamp(values / scale, -448.0, 448.0).to(tl.float8e4nv))
    tl.store(S + group, scale)


@triton.jit
def _vae_fp8_gemm(Q, W, XS, WS, Y, M, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr):
    # Group nearby row tiles for reuse of the same weight tile in L2.
    pid = tl.program_id(0)
    width = N // BN
    start = (pid // (8 * width)) * 8
    height = tl.minimum(8, tl.cdiv(M, BM) - start)
    local = pid % (8 * width)
    rows = (start + local % height).to(tl.int64) * BM + tl.arange(0, BM)
    block_n = local // height
    cols = block_n * BN + tl.arange(0, BN)
    groups = K // 128
    acc = tl.full((BM, BN), 0., tl.float32)
    for g in range(groups):
        offsets = g * 128 + tl.arange(0, 128)
        a = tl.load(Q + rows[:, None] * K + offsets[None, :], rows[:, None] < M, other=0.)
        w = tl.load(W + cols[:, None] * K + offsets[None, :])
        sx = tl.load(XS + rows * groups + g, rows < M, other=0.)
        # BN divides 128, so the entire tile shares this weight scale.
        sw = tl.load(WS + (block_n * BN // 128) * groups + g)
        partial = tl.dot(a, tl.trans(w), out_dtype=tl.float32)
        acc += partial * sx[:, None] * sw
    tl.store(Y + rows[:, None] * N + cols[None, :], acc.to(tl.bfloat16), rows[:, None] < M)


@torch.library.custom_op("hymm_pixelumm_triton_fp8::linear", mutates_args=())
def _linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    n, wk = weight.shape
    if (not x.is_cuda or x.dtype != torch.bfloat16 or wk != k or k % 128 or n % 128
            or weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.float32
            or scale.shape != (n // 128, k // 128)
            or any(t.device != x.device or not t.is_contiguous() for t in (x, weight, scale))):
        raise ValueError("Expected contiguous CUDA BF16 inputs, E4M3 weights and FP32 128x128 scales")
    if torch.cuda.get_device_capability(x.device) < (8, 9):
        raise RuntimeError("PixelUMM Triton FP8 requires SM89 or newer")
    out = x.new_empty((m, n))
    if m:
        with torch.cuda.device(x.device):
            q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
            xs = x.new_empty((m, k // 128), dtype=torch.float32)
            _vae_fp8_quantize[(m * (k // 128),)](x, q, xs, num_warps=1)
            bm, bn = (16 if m <= 16 else 64), 64
            _vae_fp8_gemm[(triton.cdiv(m, bm) * (n // bn),)](
                q, weight, xs, scale, out, m, n, k, bm, bn, num_warps=4, num_stages=2)
    return out


@_linear.register_fake
def _linear_fake(x, weight, scale):
    return x.new_empty((x.shape[0], weight.shape[0]))


class TritonFP8Linear(FP8Linear):
    """Share the serialized loader, dtype-preserving offload and BF16 checks."""

    linear_op = staticmethod(_linear)

    def __init__(self, *args, **kwargs):
        raise TypeError("Use TritonFP8Linear.from_quantized with serialized PixelUMM weights")
