"""Native MXFP4 (E2M1 payload, E8M0 scale, 1x32 blocks) GEMM primitives on AITER.

Rollout (ATOM) and actor (FSDP) call the same quantizer and GEMM so the two
policies differ only by accumulation order.
"""

from __future__ import annotations

import itertools
import os

import torch
import torch.nn.functional as F

BLOCK = 32
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_LUT: dict[torch.device, torch.Tensor] = {}
_H16_SIGN: dict[torch.device, torch.Tensor] = {}
_SR_SEED = itertools.count(int.from_bytes(os.urandom(3), "little"))


def _seed() -> int:
    return next(_SR_SEED) % (1 << 31)


def quantize(x: torch.Tensor, *, stochastic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-wise 1x32 MXFP4 with even E8M0 scales; returns (packed uint8, scale uint8)."""
    from aiter.ops.triton.quant import dynamic_mxfp4_quant

    x = x.reshape(-1, x.shape[-1]).contiguous()
    if stochastic:
        p, s = dynamic_mxfp4_quant(x, scaling_mode="even", use_sr=True, philox_seed=_seed())
    else:
        p, s = dynamic_mxfp4_quant(x, scaling_mode="even")
    return p.view(torch.uint8), s.view(torch.uint8)


def dequantize(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    lut = _LUT.get(packed.device)
    if lut is None:
        e2m1 = torch.tensor(_E2M1, dtype=torch.bfloat16)
        byte = torch.arange(256)
        lut = _LUT[packed.device] = torch.stack((e2m1[byte & 15], e2m1[byte >> 4]), -1).to(packed.device)
    m, k = packed.shape[0], packed.shape[1] * 2
    vals = lut[packed.int()].view(m, k // BLOCK, BLOCK)
    return (vals * torch.exp2(scale[:, : k // BLOCK].float() - 127).to(torch.bfloat16)[..., None]).view(m, k)


def gemm(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """``dQ(a) @ dQ(w).T`` on the native FP4 matrix cores."""
    from aiter.ops.triton.gemm_afp4wfp4 import gemm_afp4wfp4

    m = a.shape[0]
    y = torch.empty((-(-m // BLOCK) * BLOCK, w.shape[0]), dtype=out_dtype, device=a.device)
    return gemm_afp4wfp4(a, w, a_scale, w_scale, out_dtype, y)[:m]


def _operands(x2: torch.Tensor, resq: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if not resq:
        return quantize(x2)
    from lumenrl.quantization.mxfp4_kernels import resq_quantize

    return resq_quantize(x2)


def _gemm_operands(p, s, w, w_scale, m: int, dtype: torch.dtype) -> torch.Tensor:
    y = gemm(p, s, w, w_scale)
    if p.shape[0] == m:
        return y.to(dtype)
    # ResQ stacks the residual under the activation so one GEMM reads W once.
    return (y[:m].float() + y[m:].float()).to(dtype)


def linear(x: torch.Tensor, w: torch.Tensor, w_scale: torch.Tensor, resq: bool) -> torch.Tensor:
    """``Q(x) @ W`` and, with ``resq``, ``+ Q(x - dQ(Q(x))) @ W``.

    With ``resq=True`` uses a dual-activation FP4 GEMM: W is read once per output
    tile and fed to two ``dot_scaled`` MACs (main + residual) with separate fp32
    accumulators, each rounded to bf16 before adding.  Bit-identical to
    ``bf16(main @ W) + bf16(res @ W)`` and ~1.3-1.9x faster on the full forward
    (the fused quant kernel produces the two operands in one pass, and the dual
    GEMM replaces the stack + 2M output + split/sum with a single [M, N] write).
    """
    x2 = x.reshape(-1, x.shape[-1])
    if not resq:
        p, s = quantize(x2)
        return gemm(p, s, w, w_scale).to(x2.dtype).view(*x.shape[:-1], w.shape[0])
    # ResQ: fused quant produces stacked [2M, K/2]; split and use dual-A GEMM.
    from lumenrl.quantization.mxfp4_kernels import resq_gemm, resq_quantize
    stacked_p, stacked_s = resq_quantize(x2)
    m = x2.shape[0]
    main_p, res_p = stacked_p[:m], stacked_p[m:]
    main_s, res_s = stacked_s[:m], stacked_s[m:]
    return resq_gemm(main_p, res_p, w, main_s, res_s, w_scale).view(*x.shape[:-1], w.shape[0])


def _h16_sign(device: torch.device) -> torch.Tensor:
    sign = _H16_SIGN.get(device)
    if sign is None:
        gen = torch.Generator().manual_seed(0)
        sign = _H16_SIGN[device] = (torch.randint(0, 2, (16,), generator=gen) * 2 - 1).float().to(device)
    return sign


def _pad_rows(t: torch.Tensor, rows: int) -> torch.Tensor:
    return t if t.shape[0] == rows else F.pad(t, (0, 0, 0, rows - t.shape[0]))


class MXFP4Linear(torch.autograd.Function):
    """Native MXFP4 linear with an FP4 backward.

    Forward runs the rollout's recipe (incl. ResQ). Gradients follow the main
    ``Q(x) @ Q(W)`` term only: the ResQ activation residual has no activation
    gradient under the straight-through estimator, so dropping it leaves dgrad
    unbiased. dgrad uses stochastically rounded gradients against an
    independently quantized W.T; wgrad rotates the token axis of both operands
    by a signed Hadamard-16 before quantizing them.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, resq: bool) -> torch.Tensor:
        x2 = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
        m = x2.shape[0]
        wp, ws = quantize(weight.to(torch.bfloat16))
        p, s = _operands(x2, resq)
        ctx.save_for_backward(p[:m], s[:m].contiguous(), weight)
        ctx.x_shape, ctx.x_dtype = x.shape, x.dtype
        if resq:
            from lumenrl.quantization.mxfp4_kernels import resq_gemm
            return resq_gemm(p[:m], p[m:], wp, s[:m], s[m:], ws).view(*x.shape[:-1], weight.shape[0])
        return gemm(p, s, wp, ws).to(x2.dtype).view(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        from aiter.ops.triton.quant.dequant_hadamard_quant_mxfp4 import (
            dequant_hadamard_quant_mxfp4,
        )
        from aiter.ops.triton.quant.fused_quant_transpose_hadamard_mxfp4 import (
            fused_quant_transpose_hadamard_mxfp4,
        )

        xp, xs, weight = ctx.saved_tensors
        dy2 = dy.reshape(-1, dy.shape[-1]).to(torch.bfloat16)
        m = dy2.shape[0]
        rows = -(-m // BLOCK) * BLOCK
        sign = _h16_sign(dy.device)
        gp, gs, gtp, gts = fused_quant_transpose_hadamard_mxfp4(
            _pad_rows(dy2, rows).contiguous(), sign,
            use_sr_row=True, use_sr_transposed=True, philox_seed=_seed(),
        )
        wtp, wts = quantize(weight.to(torch.bfloat16).t())
        dx = gemm(gp, gs, wtp, wts)[:m].view(ctx.x_shape).to(ctx.x_dtype)
        dw = None
        if ctx.needs_input_grad[1]:
            xtp, xts = dequant_hadamard_quant_mxfp4(_pad_rows(xp, rows), _pad_rows(xs, rows), sign)
            dw = gemm(gtp, gts, xtp, xts).to(weight.dtype)
        return dx, dw, None
