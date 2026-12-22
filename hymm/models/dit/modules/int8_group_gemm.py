"""Inference-only W8A8 for Hy-Nomas [N, ceil(K/128)] FP32 scales.

Independent specialization of the block scaling algorithm in vLLM v0.15.1
(vllm/model_executor/layers/quantization/utils/int8_utils.py). Quantization
blocks are 1x128 regardless of the output tile. No vLLM runtime required.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _quantize128(X, Q, S, K: tl.constexpr, GROUPS: tl.constexpr):
    # One program per token/group. A partial group never reads the next row.
    idx = tl.program_id(0).to(tl.int64)
    col = (idx % GROUPS) * 128 + tl.arange(0, 128)
    offset = (idx // GROUPS) * K + col
    value = tl.load(X + offset, col < K, other=0.).to(tl.float32)
    peak = tl.max(tl.abs(value), axis=0)
    scale = tl.where(peak > 0., peak / 127., 1.)
    # Avoid fast reciprocal rounding a half-integer across the quantization boundary.
    normalized = tl.div_rn(tl.abs(value) * 127., tl.where(peak > 0., peak, 1.))
    mag = tl.minimum(127., tl.floor(normalized + 0.5))
    tl.store(Q + offset, tl.where(value < 0., -mag, mag).to(tl.int8), col < K)
    tl.store(S + idx, scale)


@triton.jit
def _gemm128(Q, W, XS, WS, Bias, Out, M, N: tl.constexpr, K: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    groups = tl.cdiv(K, 128)
    acc = tl.full((BM, BN), 0., tl.float32)
    for g in range(groups):
        k = g * 128 + tl.arange(0, 128)
        a = tl.load(Q + rows[:, None] * K + k[None, :],
                    (rows[:, None] < M) & (k[None, :] < K), other=0)
        b = tl.load(W + cols[:, None] * K + k[None, :],
                    (cols[:, None] < N) & (k[None, :] < K), other=0)
        dot = tl.dot(a, tl.trans(b), out_dtype=tl.int32)
        sx = tl.load(XS + rows * groups + g, rows < M, other=0.)
        sw = tl.load(WS + cols * groups + g, cols < N, other=0.)
        acc += dot.to(tl.float32) * (sx[:, None] * sw[None, :])
    if Bias is not None:
        acc += tl.load(Bias + cols, cols < N, other=0.).to(tl.float32)[None, :]
    tl.store(Out + rows[:, None] * N + cols[None, :], acc,
             (rows[:, None] < M) & (cols[None, :] < N))


def group128_linear(x, weight, scales, bias=None):
    """Quantize activations per token/group, then fuse INT8 dot, scales and bias."""
    n, k = weight.shape
    groups = triton.cdiv(k, 128)
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.shape[-1] != k:
        raise ValueError("W8A8 expects CUDA BF16 activations with matching input dimension")
    if (weight.dtype != torch.int8 or scales.dtype != torch.float32
            or scales.shape != (n, groups) or (bias is not None and bias.shape != (n,))):
        raise ValueError("Invalid INT8 weight, FP32 group scales or bias")
    if any(t.device != x.device or not t.is_contiguous()
           for t in (weight, scales, bias) if t is not None):
        raise ValueError("W8A8 requires contiguous parameters on the activation device")
    m = x.numel() // k
    out = x.new_empty((*x.shape[:-1], n))
    if not m:
        return out
    with torch.cuda.device(x.device):
        q = torch.empty((m, k), dtype=torch.int8, device=x.device)
        xs = torch.empty((m, groups), dtype=torch.float32, device=x.device)
        _quantize128[(m * groups,)](x.contiguous(), q, xs, k, groups, num_warps=1)
        bm, bn = (16 if m <= 16 else 64), 64
        grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
        _gemm128[grid](q, weight, xs, scales, bias, out, m, n, k, bm, bn,
                       num_warps=4, num_stages=2)
    return out
