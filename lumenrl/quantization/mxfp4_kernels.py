"""Triton kernels for the MXFP4 ResQ activation path."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from aiter.ops.triton._triton_kernels.quant.quant import _mxfp4_quant_op

_BLOCK_M = 32
_BLOCK_K = 128


@triton.jit
def _e2m1_decode(packed, scale, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    code = tl.join(packed & 0xF, packed >> 4).reshape(BLOCK_M, BLOCK_K).to(tl.int32)
    exp = (code >> 1) & 3
    man = (code & 1).to(tl.float32)
    mag = tl.where(exp == 0, 0.5 * man, (1.0 + 0.5 * man) * tl.exp2((exp - 1).to(tl.float32)))
    val = tl.where((code & 8) != 0, -mag, mag).reshape(BLOCK_M, BLOCK_K // 32, 32)
    return (val * tl.exp2(scale.to(tl.float32) - 127.0)[:, :, None]).reshape(BLOCK_M, BLOCK_K)


@triton.jit
def _resq_quant_kernel(
    x_ptr, p_ptr, s_ptr, M, K, stride_xm,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_p = tl.program_id(1) * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
    offs_s = tl.program_id(1) * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32)
    row = (offs_m < M)[:, None]
    x = tl.load(
        x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :],
        mask=row & (offs_k < K)[None, :], other=0.0,
    ).to(tl.float32)
    xp, xs = _mxfp4_quant_op(x, BLOCK_K, BLOCK_M, 32)
    # The residual is rounded to bf16 first, exactly as the unfused path feeds it.
    d = (x - _e2m1_decode(xp, xs, BLOCK_M, BLOCK_K)).to(tl.bfloat16).to(tl.float32)
    dp, ds = _mxfp4_quant_op(d, BLOCK_K, BLOCK_M, 32)

    p_rows = offs_m[:, None].to(tl.int64) * (K // 2)
    s_rows = offs_m[:, None].to(tl.int64) * (K // 32)
    p_mask = row & (offs_p < K // 2)[None, :]
    s_mask = row & (offs_s < K // 32)[None, :]
    tl.store(p_ptr + p_rows + offs_p[None, :], xp, mask=p_mask)
    tl.store(p_ptr + p_rows + M * (K // 2) + offs_p[None, :], dp, mask=p_mask)
    tl.store(s_ptr + s_rows + offs_s[None, :], xs, mask=s_mask)
    tl.store(s_ptr + s_rows + M * (K // 32) + offs_s[None, :], ds, mask=s_mask)


def resq_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Stacked ``[Q(x); Q(x - dQ(Q(x)))]`` as (packed ``[2M, K/2]``, scale ``[2M, K/32]``)."""
    m, k = x.shape
    if x.stride(-1) != 1:
        x = x.contiguous()
    packed = torch.empty((2 * m, k // 2), dtype=torch.uint8, device=x.device)
    scale = torch.empty((2 * m, k // 32), dtype=torch.uint8, device=x.device)
    grid = (triton.cdiv(m, _BLOCK_M), triton.cdiv(k, _BLOCK_K))
    _resq_quant_kernel[grid](x, packed, scale, m, k, x.stride(0), BLOCK_M=_BLOCK_M, BLOCK_K=_BLOCK_K)
    return packed, scale
