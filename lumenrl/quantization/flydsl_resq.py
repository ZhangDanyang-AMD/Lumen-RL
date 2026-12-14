"""Dual-plane activation ABI for the gfx950 Qwen3 AITER mixed MoE kernels."""

import os

import torch
import triton
import triton.language as tl

from .mxfp4_kernels import _e2m1_decode, _mxfp4_quant_op, resq_quantize

# Sorted-row quantization saves a launch but amplifies padded work, especially
# at FC1 where the eight routes share a payload. Opt in for comparisons.
_FUSE = os.getenv("RESQ_FUSE", "none")
if _FUSE not in ("none", "fc2", "both"):
    raise ValueError("RESQ_FUSE must be none, fc2 or both")


@triton.jit
def _pack_sorted(
    x,
    ids,
    valid,
    payload,
    dst,
    tokens,
    stride,
    row_stride,
    K: tl.constexpr,
    FC2: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    base = tl.program_id(0) * BM
    limit = tl.load(valid)
    if base >= limit:
        return
    row = base + tl.arange(0, BM)[:, None]
    code = tl.load(ids + row, mask=row < limit, other=-1)
    token = code & 0xFFFFFF
    route = (code >> 24) & 255
    mask = (token < tokens) & (route < 8)
    if FC2:
        idx = token * 8 + route
        rows = tokens * 8
        write = mask
    else:
        # All routes need a scale; only slot zero owns the shared payload.
        idx = token
        rows = tokens
        write = mask & (route == 0)
    kb = tl.program_id(1) * BK
    val = tl.load(
        x + idx * row_stride + kb + tl.arange(0, BK)[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    p, s = _mxfp4_quant_op(val, BK, BM, 32)
    delta = (val - _e2m1_decode(p, s, BM, BK)).to(tl.bfloat16).to(tl.float32)
    rp, rs = _mxfp4_quant_op(delta, BK, BM, 32)
    out = payload + idx * (K // 2) + kb // 2 + tl.arange(0, BK // 2)[None, :]
    tl.store(out, p, mask=write)
    tl.store(out + rows * (K // 2), rp, mask=write)
    col = kb // 32 + tl.arange(0, BK // 32)[None, :]
    offset = (
        row // 32 * K
        + col // 8 * 256
        + col % 4 * 64
        + row % 16 * 4
        + col % 8 // 4 * 2
        + row % 32 // 16
    )
    tl.store(dst + offset, s)
    tl.store(dst + stride + offset, rs)


@triton.jit
def _route_scales(
    src, ids, valid, dst, tokens, stride, COLS: tl.constexpr, FC2: tl.constexpr
):
    # Each sorted row encodes [route:8, token:24]. FC1 shares a token across
    # routes, whereas FC2 reads the post-SiLU row of this particular route.
    row = tl.program_id(0) * 32 + tl.arange(0, 32)[:, None]
    col = tl.program_id(1) * 8 + tl.arange(0, 8)[None, :]
    live = row < tl.load(valid)
    code = tl.load(ids + row, mask=live, other=-1)
    token = code & 0xFFFFFF
    route = (code >> 24) & 255
    mask = live & (token < tokens) & (route < 8)
    if FC2:
        idx = token * 8 + route
        rows = tokens * 8
    else:
        idx = token
        rows = tokens
    # AITER mx_scale_shuffle_idx: one 32x8 E8M0 block per program.
    offset = (
        row // 32 * COLS * 32
        + col // 8 * 256
        + col % 4 * 64
        + row % 16 * 4
        + col % 8 // 4 * 2
        + row % 32 // 16
    )
    for plane in tl.static_range(2):
        scale = tl.load(src + (idx + plane * rows) * COLS + col, mask=mask, other=0)
        tl.store(dst + plane * stride + offset, scale)


def pack(x, ids, valid, tokens, *, fc2, fuse=_FUSE):
    k = 768 if fc2 else 2048
    rows = tokens * (8 if fc2 else 1)
    if x.shape != (rows, k) or x.dtype != torch.bfloat16 or not ids.is_contiguous():
        raise ValueError(f"unsupported ResQ input: {x.shape}, {x.dtype}")
    # Fixed upper bound avoids a GPU->CPU sync on the live sorted count.
    # Both kernels compute the same stride independently of the launch grid.
    cols = k // 32
    capacity = tokens * 8 + 128 * 256
    blocks = triton.cdiv(ids.numel(), 32)
    if blocks * 32 > capacity:
        raise ValueError("AITER MoE sort exceeds dual-plane capacity")
    routed = torch.empty((2, capacity, cols), device=x.device, dtype=torch.uint8)
    if fuse == "both" or (fuse == "fc2" and fc2):
        if x.stride(-1) != 1:
            x = x.contiguous()
        payload = torch.empty((2 * rows, k // 2), device=x.device, dtype=torch.uint8)
        _pack_sorted[(blocks * 2, k // 256)](
            x,
            ids,
            valid,
            payload,
            routed,
            tokens,
            capacity * cols,
            x.stride(0),
            k,
            fc2,
            16,
            256,
            num_warps=4,
        )
    else:
        payload, scales = resq_quantize(x)
        _route_scales[(blocks, cols // 8)](
            scales, ids, valid, routed, tokens, capacity * cols, cols, fc2, num_warps=1
        )
    # Views retain both planes. Never clone these before the kernel launch.
    return (
        payload[:rows].view(torch.float4_e2m1fn_x2),
        routed[0].view(torch.float8_e8m0fnu),
    )
