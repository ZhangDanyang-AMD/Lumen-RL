"""Dual-plane activation ABI for the gfx950 Qwen3 AITER mixed MoE kernels."""

import torch
import triton
import triton.language as tl

from .mxfp4_kernels import resq_quantize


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


def pack(x, ids, valid, tokens, *, fc2):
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
    payload, scales = resq_quantize(x)
    routed = torch.empty((2, capacity, cols), device=x.device, dtype=torch.uint8)
    _route_scales[(blocks, cols // 8)](
        scales, ids, valid, routed, tokens, capacity * cols, cols, fc2, num_warps=1
    )
    # Views retain both planes. Never clone these before the kernel launch.
    return (
        payload[:rows].view(torch.float4_e2m1fn_x2),
        routed[0].view(torch.float8_e8m0fnu),
    )
