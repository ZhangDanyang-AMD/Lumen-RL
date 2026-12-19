"""Native MXFP4 (E2M1 payload, E8M0 scale, 1x32 blocks) GEMM primitives on AITER.

Rollout (ATOM) and actor (FSDP) call the same quantizer and GEMM so the two
policies differ only by accumulation order.
"""

from __future__ import annotations

import contextlib
import itertools
import os
from typing import Any

import torch
import torch.nn.functional as F

BLOCK = 32
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_LUT: dict[torch.device, torch.Tensor] = {}
_H16_SIGN: dict[torch.device, torch.Tensor] = {}
_SR_SEED = itertools.count(int.from_bytes(os.urandom(3), "little"))

# Step-scoped FP4 weight cache for multi-micro-batch actor forward/recompute/backward
# within one optimizer step (weights are invariant until optimizer.step()).
_STEP_CACHE_EPOCH = 0
_STEP_CACHE_ACTIVE = False
_STEP_CACHE_SLOTS: list[dict[str, Any]] = []


@contextlib.contextmanager
def mxfp4_step_weight_cache():
    """Cache quantized + preshuffled weights across micro-batches & checkpoint recomputes
    within a single optimizer step, then immediately release all buffers on exit."""
    global _STEP_CACHE_EPOCH, _STEP_CACHE_ACTIVE
    _STEP_CACHE_EPOCH += 1
    prev = _STEP_CACHE_ACTIVE
    _STEP_CACHE_ACTIVE = True
    try:
        yield
    finally:
        _STEP_CACHE_ACTIVE = prev
        if not prev:
            for slot in _STEP_CACHE_SLOTS:
                slot.clear()
            _STEP_CACHE_SLOTS.clear()


def _seed() -> int:
    return next(_SR_SEED) % (1 << 31)


def can_preshuffle(n: int, k: int) -> bool:
    """Preshuffled ASM/Triton FP4 kernels require N % 16 == 0 and K % 256 == 0."""
    return (n % 16 == 0) and (k >= 256) and (k % 256 == 0)


def quantize(x: torch.Tensor, *, stochastic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-wise 1x32 MXFP4 with even E8M0 scales; returns (packed uint8, scale uint8)."""
    from aiter.ops.triton.quant import dynamic_mxfp4_quant

    x = x.reshape(-1, x.shape[-1]).contiguous()
    if stochastic:
        p, s = dynamic_mxfp4_quant(x, scaling_mode="even", use_sr=True, philox_seed=_seed())
    else:
        p, s = dynamic_mxfp4_quant(x, scaling_mode="even")
    return p.view(torch.uint8), s.view(torch.uint8)


def quantize_weight_preshuffled(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 weight ``[N, K]`` and preshuffle into the shared ASM/Triton layout."""
    from aiter import dtypes
    from aiter.ops.shuffle import shuffle_weight
    from lumenrl.quantization.mxfp4_kernels import shuffle_scale_fast

    wp, ws = quantize(w.to(torch.bfloat16))
    w_asm = shuffle_weight(wp.view(dtypes.fp4x2), layout=(16, 16))
    ws_asm = shuffle_scale_fast(ws).view(dtypes.fp8_e8m0)
    return w_asm, ws_asm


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


def _pad_rows(t: torch.Tensor, rows: int) -> torch.Tensor:
    return t if t.shape[0] == rows else F.pad(t, (0, 0, 0, rows - t.shape[0]))


def linear_preshuffled(
    x: torch.Tensor,
    w_asm: torch.Tensor,
    ws_asm: torch.Tensor,
    resq: bool,
) -> torch.Tensor:
    """Fast MXFP4 linear over preshuffled weights (ASM/CK for large M, split-K Triton for small M).

    Bit-identical to the unfused ``bf16(Q(x) @ W) + bf16(Q(res) @ W)`` path across all M.
    """
    import aiter
    from aiter import dtypes
    from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import gemm_afp4wfp4_preshuffle
    from lumenrl.quantization.mxfp4_kernels import (
        resq_quantize_preshuffled,
        shuffle_scale_fast,
    )

    x2 = x.reshape(-1, x.shape[-1])
    if x2.dtype != torch.bfloat16:
        x2 = x2.to(torch.bfloat16)
    m, k = x2.shape
    n = w_asm.shape[0]

    if resq:
        m2 = 2 * m
        if m2 >= 32:
            sp, ss_shuf, _ = resq_quantize_preshuffled(x2, pad_packed_32=True, need_raw_main_scale=False)
            y2 = aiter.gemm_a4w4(
                sp.view(dtypes.fp4x2), w_asm, ss_shuf.view(dtypes.fp8_e8m0), ws_asm,
                dtype=dtypes.bf16, bpreshuffle=True,
            )
            y = y2[:m].add_(y2[m:m2])
        else:
            sp, ss_shuf, _ = resq_quantize_preshuffled(x2, pad_packed_32=False, need_raw_main_scale=False)
            w_triton = w_asm.view(torch.uint8).view(n // 16, (k // 2) * 16)
            ws_stripe = ws_asm.view(torch.uint8).view(-1, ws_asm.shape[-1] * 32)
            y2 = gemm_afp4wfp4_preshuffle(sp, w_triton, ss_shuf, ws_stripe, dtype=torch.bfloat16)
            y = y2[:m].add_(y2[m:m2])
    else:
        p, s = quantize(x2)
        if m >= 256:
            p_pad = _pad_rows(p, -(-m // BLOCK) * BLOCK)
            s_shuf = shuffle_scale_fast(s).view(dtypes.fp8_e8m0)
            y = aiter.gemm_a4w4(
                p_pad.view(dtypes.fp4x2), w_asm, s_shuf, ws_asm,
                dtype=dtypes.bf16, bpreshuffle=True,
            )[:m]
        else:
            w_triton = w_asm.view(torch.uint8).view(n // 16, (k // 2) * 16)
            ws_stripe = ws_asm.view(torch.uint8).view(-1, ws_asm.shape[-1] * 32)
            s_sh = s if m < 32 else shuffle_scale_fast(s)
            xs_in = s_sh if m < 32 else s_sh.view(-1, s_sh.shape[-1] * 32)
            y = gemm_afp4wfp4_preshuffle(p, w_triton, xs_in, ws_stripe, dtype=torch.bfloat16)

    return y.to(x.dtype).view(*x.shape[:-1], n)


def _operands(x2: torch.Tensor, resq: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if not resq:
        return quantize(x2)
    from lumenrl.quantization.mxfp4_kernels import resq_quantize

    return resq_quantize(x2)


def _gemm_operands(p, s, w, w_scale, m: int, dtype: torch.dtype) -> torch.Tensor:
    y = gemm(p, s, w, w_scale)
    if p.shape[0] == m:
        return y.to(dtype)
    return (y[:m].float() + y[m:].float()).to(dtype)


def linear(x: torch.Tensor, w: torch.Tensor, w_scale: torch.Tensor, resq: bool) -> torch.Tensor:
    """``Q(x) @ W`` and, with ``resq``, ``+ Q(x - dQ(Q(x))) @ W`` (unshuffled weight entry)."""
    x2 = x.reshape(-1, x.shape[-1])
    if not resq:
        p, s = quantize(x2)
        return gemm(p, s, w, w_scale).to(x.dtype).view(*x.shape[:-1], w.shape[0])
    from lumenrl.quantization.mxfp4_kernels import resq_gemm, resq_quantize

    m = x2.shape[0]
    sp, ss = resq_quantize(x2)
    return resq_gemm(sp[:m], sp[m:], w, ss[:m], ss[m:], w_scale).to(x.dtype).view(*x.shape[:-1], w.shape[0])


def _h16_sign(device: torch.device) -> torch.Tensor:
    sign = _H16_SIGN.get(device)
    if sign is None:
        gen = torch.Generator().manual_seed(0)
        sign = _H16_SIGN[device] = (torch.randint(0, 2, (16,), generator=gen) * 2 - 1).float().to(device)
    return sign


class MXFP4Linear(torch.autograd.Function):
    """Native MXFP4 linear with an FP4 backward.

    Uses preshuffled ASM/CK ``gemm_a4w4`` for large token counts and caches
    quantized weights across micro-batches & activation-checkpoint recomputes
    when ``mxfp4_step_weight_cache()`` is active.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, resq: bool, cache_slot: dict[str, Any] | None = None) -> torch.Tensor:
        import aiter
        from aiter import dtypes
        from lumenrl.quantization.mxfp4_kernels import (
            resq_quantize,
            resq_quantize_preshuffled,
            shuffle_scale_fast,
        )

        x2 = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
        m, k = x2.shape
        n = weight.shape[0]
        use_preshuf = can_preshuffle(n, k) and ((2 * m if resq else m) >= 256)

        ctx.cache_slot = cache_slot
        ctx.x_shape, ctx.x_dtype = x.shape, x.dtype

        if use_preshuf:
            w_asm = ws_asm = None
            if _STEP_CACHE_ACTIVE and cache_slot is not None:
                if cache_slot.get("epoch") != _STEP_CACHE_EPOCH:
                    cache_slot.clear()
                    cache_slot["epoch"] = _STEP_CACHE_EPOCH
                    _STEP_CACHE_SLOTS.append(cache_slot)
                pair = cache_slot.get("fwd")
                if pair is not None:
                    w_asm, ws_asm = pair
            if w_asm is None:
                w_asm, ws_asm = quantize_weight_preshuffled(weight)
                if _STEP_CACHE_ACTIVE and cache_slot is not None:
                    cache_slot["fwd"] = (w_asm, ws_asm)

            if resq:
                m2 = 2 * m
                need_save = any(ctx.needs_input_grad)
                sp, ss_shuf, raw_s = resq_quantize_preshuffled(
                    x2, pad_packed_32=True, need_raw_main_scale=need_save,
                )
                if need_save:
                    ctx.save_for_backward(sp[:m], raw_s, weight)
                y2 = aiter.gemm_a4w4(
                    sp.view(dtypes.fp4x2), w_asm, ss_shuf.view(dtypes.fp8_e8m0), ws_asm,
                    dtype=dtypes.bf16, bpreshuffle=True,
                )
                return (y2[:m] + y2[m:m2]).view(*x.shape[:-1], n).to(x.dtype)

            xp, xs = quantize(x2)
            ctx.save_for_backward(xp, xs, weight)
            xp_pad = _pad_rows(xp, -(-m // BLOCK) * BLOCK)
            xs_shuf = shuffle_scale_fast(xs).view(dtypes.fp8_e8m0)
            y = aiter.gemm_a4w4(
                xp_pad.view(dtypes.fp4x2), w_asm, xs_shuf, ws_asm,
                dtype=dtypes.bf16, bpreshuffle=True,
            )[:m]
            return y.view(*x.shape[:-1], n).to(x.dtype)

        wp, ws = quantize(weight.to(torch.bfloat16))
        if resq:
            sp, ss = resq_quantize(x2)
            ctx.save_for_backward(sp[:m], ss[:m].contiguous(), weight)
            y2 = gemm(sp, ss, wp, ws)
            return (y2[:m] + y2[m : 2 * m]).view(*x.shape[:-1], n).to(x.dtype)
        xp, xs = quantize(x2)
        ctx.save_for_backward(xp, xs, weight)
        return gemm(xp, xs, wp, ws).view(*x.shape[:-1], n).to(x.dtype)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        import aiter
        from aiter import dtypes
        from aiter.ops.shuffle import shuffle_weight
        from aiter.ops.triton.quant.dequant_hadamard_quant_mxfp4 import (
            dequant_hadamard_quant_mxfp4,
        )
        from aiter.ops.triton.quant.fused_quant_transpose_hadamard_mxfp4 import (
            fused_quant_transpose_hadamard_mxfp4,
        )
        from lumenrl.quantization.mxfp4_kernels import shuffle_scale_fast

        xp, xs, weight = ctx.saved_tensors
        cache_slot = ctx.cache_slot
        dy2 = dy.reshape(-1, dy.shape[-1]).to(torch.bfloat16)
        m, n = dy2.shape
        k = weight.shape[1]
        need_wgrad = bool(ctx.needs_input_grad[1])
        # Align padded rows to 256 when wgrad/dgrad can use preshuffled ASM gemm_a4w4
        # (can_preshuffle(k, rows) requires rows % 256 == 0; zero-padded tail rows
        # contribute exact 0 to dw = dy^T @ x and enable fused swizzle_scale/shuffle_data).
        want_256 = (k % 16 == 0) and (n >= 256) and (m >= 128)
        row_align = 256 if want_256 else BLOCK
        rows = -(-m // row_align) * row_align
        dgrad_asm = can_preshuffle(k, n) and rows >= 256
        wgrad_asm = can_preshuffle(k, rows) and n >= 256
        fuse_swizzle = (
            dgrad_asm
            and (rows % 256 == 0)
            and (n % 256 == 0)
            and (not need_wgrad or (wgrad_asm and k >= 256 and k % 256 == 0))
        )
        sign = _h16_sign(dy.device)
        gp, gs, gtp, gts = fused_quant_transpose_hadamard_mxfp4(
            _pad_rows(dy2, rows).contiguous(), sign,
            use_sr_row=True, use_sr_transposed=True, philox_seed=_seed(),
            swizzle_scale=fuse_swizzle,
        )

        # dgrad: [rows, N] @ [K, N]^T -> [rows, K]
        if dgrad_asm:
            wt_asm = wts_asm = None
            if _STEP_CACHE_ACTIVE and cache_slot is not None and cache_slot.get("epoch") == _STEP_CACHE_EPOCH:
                pair = cache_slot.get("bwd")
                if pair is not None:
                    wt_asm, wts_asm = pair
            if wt_asm is None:
                wt_asm, wts_asm = quantize_weight_preshuffled(weight.to(torch.bfloat16).t())
                if _STEP_CACHE_ACTIVE and cache_slot is not None and cache_slot.get("epoch") == _STEP_CACHE_EPOCH:
                    cache_slot["bwd"] = (wt_asm, wts_asm)
            gs_shuf = (
                gs.view(rows, n // BLOCK).view(dtypes.fp8_e8m0)
                if fuse_swizzle
                else shuffle_scale_fast(gs.view(torch.uint8)).view(dtypes.fp8_e8m0)
            )
            dx = aiter.gemm_a4w4(
                gp.view(dtypes.fp4x2), wt_asm, gs_shuf, wts_asm,
                dtype=dtypes.bf16, bpreshuffle=True,
            )[:m].view(ctx.x_shape).to(ctx.x_dtype)
        else:
            wtp, wts = quantize(weight.to(torch.bfloat16).t())
            dx = gemm(gp, gs, wtp, wts)[:m].view(ctx.x_shape).to(ctx.x_dtype)

        dw = None
        if need_wgrad:
            xtp, xts = dequant_hadamard_quant_mxfp4(
                _pad_rows(xp, rows), _pad_rows(xs, rows), sign,
                swizzle_scale=fuse_swizzle, shuffle_data=fuse_swizzle,
            )
            if wgrad_asm:
                if fuse_swizzle:
                    xt_asm = xtp.view(dtypes.fp4x2)
                    xts_asm = xts.view(k, rows // BLOCK).view(dtypes.fp8_e8m0)
                    gts_shuf = gts.view(n, rows // BLOCK).view(dtypes.fp8_e8m0)
                    dw = aiter.gemm_a4w4(
                        gtp.view(dtypes.fp4x2), xt_asm, gts_shuf, xts_asm,
                        dtype=dtypes.bf16, bpreshuffle=True,
                    )[:n].to(weight.dtype)
                else:
                    xt_asm = shuffle_weight(xtp.view(dtypes.fp4x2), layout=(16, 16))
                    xts_asm = shuffle_scale_fast(xts.view(torch.uint8)).view(dtypes.fp8_e8m0)
                    gts_shuf = shuffle_scale_fast(gts.view(torch.uint8)).view(dtypes.fp8_e8m0)
                    gtp_pad = _pad_rows(gtp.view(torch.uint8), -(-n // BLOCK) * BLOCK)
                    dw = aiter.gemm_a4w4(
                        gtp_pad.view(dtypes.fp4x2), xt_asm, gts_shuf, xts_asm,
                        dtype=dtypes.bf16, bpreshuffle=True,
                    )[:n].to(weight.dtype)
            else:
                dw = gemm(gtp, gts, xtp, xts).to(weight.dtype)
        return dx, dw, None, None


def _merged_fwd_core(ctx, x: torch.Tensor, weights: tuple[torch.Tensor, ...], resq: bool, cache_slot: dict[str, Any] | None):
    import aiter
    from aiter import dtypes
    from lumenrl.quantization.mxfp4_kernels import (
        resq_quantize,
        resq_quantize_preshuffled,
        shuffle_scale_fast,
    )

    sizes = tuple(int(w.shape[0]) for w in weights)
    ctx.sizes = sizes
    ctx.cache_slot = cache_slot
    ctx.x_shape, ctx.x_dtype = x.shape, x.dtype

    x2 = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
    m, k = x2.shape
    n = sum(sizes)
    use_preshuf = can_preshuffle(n, k) and ((2 * m if resq else m) >= 256)

    if use_preshuf:
        w_asm = ws_asm = None
        if _STEP_CACHE_ACTIVE and cache_slot is not None:
            if cache_slot.get("epoch") != _STEP_CACHE_EPOCH:
                cache_slot.clear()
                cache_slot["epoch"] = _STEP_CACHE_EPOCH
                _STEP_CACHE_SLOTS.append(cache_slot)
            pair = cache_slot.get("fwd")
            if pair is not None:
                w_asm, ws_asm = pair
        if w_asm is None:
            w_cat = torch.cat([w.to(torch.bfloat16) for w in weights], dim=0)
            w_asm, ws_asm = quantize_weight_preshuffled(w_cat)
            del w_cat
            if _STEP_CACHE_ACTIVE and cache_slot is not None:
                cache_slot["fwd"] = (w_asm, ws_asm)

        if resq:
            m2 = 2 * m
            need_save = any(ctx.needs_input_grad)
            sp, ss_shuf, raw_s = resq_quantize_preshuffled(
                x2, pad_packed_32=True, need_raw_main_scale=need_save,
            )
            if need_save:
                ctx.save_for_backward(sp[:m], raw_s, *weights)
            y2 = aiter.gemm_a4w4(
                sp.view(dtypes.fp4x2), w_asm, ss_shuf.view(dtypes.fp8_e8m0), ws_asm,
                dtype=dtypes.bf16, bpreshuffle=True,
            )
            y = (y2[:m] + y2[m:m2]).view(*x.shape[:-1], n).to(x.dtype)
        else:
            xp, xs = quantize(x2)
            ctx.save_for_backward(xp, xs, *weights)
            xp_pad = _pad_rows(xp, -(-m // BLOCK) * BLOCK)
            xs_shuf = shuffle_scale_fast(xs).view(dtypes.fp8_e8m0)
            y = aiter.gemm_a4w4(
                xp_pad.view(dtypes.fp4x2), w_asm, xs_shuf, ws_asm,
                dtype=dtypes.bf16, bpreshuffle=True,
            )[:m].view(*x.shape[:-1], n).to(x.dtype)
        return y.split(sizes, dim=-1)

    w_cat = torch.cat([w.to(torch.bfloat16) for w in weights], dim=0)
    wp, ws = quantize(w_cat)
    del w_cat
    if resq:
        sp, ss = resq_quantize(x2)
        ctx.save_for_backward(sp[:m], ss[:m].contiguous(), *weights)
        y2 = gemm(sp, ss, wp, ws)
        y = (y2[:m] + y2[m : 2 * m]).view(*x.shape[:-1], n).to(x.dtype)
    else:
        xp, xs = quantize(x2)
        ctx.save_for_backward(xp, xs, *weights)
        y = gemm(xp, xs, wp, ws).view(*x.shape[:-1], n).to(x.dtype)
    return y.split(sizes, dim=-1)


def _merged_bwd_core(ctx, dys: tuple[torch.Tensor, ...]):
    import aiter
    from aiter import dtypes
    from aiter.ops.shuffle import shuffle_weight
    from aiter.ops.triton.quant.dequant_hadamard_quant_mxfp4 import (
        dequant_hadamard_quant_mxfp4,
    )
    from aiter.ops.triton.quant.fused_quant_transpose_hadamard_mxfp4 import (
        fused_quant_transpose_hadamard_mxfp4,
    )
    from lumenrl.quantization.mxfp4_kernels import (
        pack_merged_dys_padded,
        shuffle_scale_fast,
    )

    saved = ctx.saved_tensors
    xp, xs = saved[0], saved[1]
    weights = saved[2:]
    sizes = ctx.sizes
    cache_slot = ctx.cache_slot

    m = dys[0].numel() // sizes[0]
    n = sum(sizes)
    k = weights[0].shape[1]
    need_any_wgrad = any(ctx.needs_input_grad[1 : 1 + len(weights)])
    want_256 = (k % 16 == 0) and (n >= 256) and (m >= 128)
    row_align = 256 if want_256 else BLOCK
    rows = -(-m // row_align) * row_align
    dgrad_asm = can_preshuffle(k, n) and rows >= 256
    wgrad_asm = can_preshuffle(k, rows) and n >= 256
    fuse_swizzle = (
        dgrad_asm
        and (rows % 256 == 0)
        and (n % 256 == 0)
        and (not need_any_wgrad or (wgrad_asm and k >= 256 and k % 256 == 0))
    )
    dy_pad = pack_merged_dys_padded(dys, sizes, m, rows)

    sign = _h16_sign(dy_pad.device)
    gp, gs, gtp, gts = fused_quant_transpose_hadamard_mxfp4(
        dy_pad, sign,
        use_sr_row=True, use_sr_transposed=True, philox_seed=_seed(),
        swizzle_scale=fuse_swizzle,
    )
    del dy_pad

    if dgrad_asm:
        wt_asm = wts_asm = None
        if _STEP_CACHE_ACTIVE and cache_slot is not None and cache_slot.get("epoch") == _STEP_CACHE_EPOCH:
            pair = cache_slot.get("bwd")
            if pair is not None:
                wt_asm, wts_asm = pair
        if wt_asm is None:
            w_cat_t = torch.cat([w.to(torch.bfloat16) for w in weights], dim=0).t()
            wt_asm, wts_asm = quantize_weight_preshuffled(w_cat_t)
            del w_cat_t
            if _STEP_CACHE_ACTIVE and cache_slot is not None and cache_slot.get("epoch") == _STEP_CACHE_EPOCH:
                cache_slot["bwd"] = (wt_asm, wts_asm)
        gs_shuf = (
            gs.view(rows, n // BLOCK).view(dtypes.fp8_e8m0)
            if fuse_swizzle
            else shuffle_scale_fast(gs.view(torch.uint8)).view(dtypes.fp8_e8m0)
        )
        dx = aiter.gemm_a4w4(
            gp.view(dtypes.fp4x2), wt_asm, gs_shuf, wts_asm,
            dtype=dtypes.bf16, bpreshuffle=True,
        )[:m].view(ctx.x_shape).to(ctx.x_dtype)
    else:
        w_cat_t = torch.cat([w.to(torch.bfloat16) for w in weights], dim=0).t()
        wtp, wts = quantize(w_cat_t)
        del w_cat_t
        dx = gemm(gp, gs, wtp, wts)[:m].view(ctx.x_shape).to(ctx.x_dtype)

    dws = [None] * len(weights)
    if need_any_wgrad:
        xtp, xts = dequant_hadamard_quant_mxfp4(
            _pad_rows(xp, rows), _pad_rows(xs, rows), sign,
            swizzle_scale=fuse_swizzle, shuffle_data=fuse_swizzle,
        )
        if wgrad_asm:
            if fuse_swizzle:
                xt_asm = xtp.view(dtypes.fp4x2)
                xts_asm = xts.view(k, rows // BLOCK).view(dtypes.fp8_e8m0)
                gts_shuf = gts.view(n, rows // BLOCK).view(dtypes.fp8_e8m0)
                dw_cat = aiter.gemm_a4w4(
                    gtp.view(dtypes.fp4x2), xt_asm, gts_shuf, xts_asm,
                    dtype=dtypes.bf16, bpreshuffle=True,
                )[:n]
            else:
                xt_asm = shuffle_weight(xtp.view(dtypes.fp4x2), layout=(16, 16))
                xts_asm = shuffle_scale_fast(xts.view(torch.uint8)).view(dtypes.fp8_e8m0)
                gts_shuf = shuffle_scale_fast(gts.view(torch.uint8)).view(dtypes.fp8_e8m0)
                gtp_pad = _pad_rows(gtp.view(torch.uint8), -(-n // BLOCK) * BLOCK)
                dw_cat = aiter.gemm_a4w4(
                    gtp_pad.view(dtypes.fp4x2), xt_asm, gts_shuf, xts_asm,
                    dtype=dtypes.bf16, bpreshuffle=True,
                )[:n]
        else:
            dw_cat = gemm(gtp, gts, xtp, xts)
        for idx, chunk in enumerate(dw_cat.split(sizes, dim=0)):
            if ctx.needs_input_grad[1 + idx]:
                dws[idx] = chunk.to(weights[idx].dtype)
    return dx, *dws


class MXFP4Merged2Linear(torch.autograd.Function):
    """Fused 2-way shared-input MXFP4 linear (e.g. ``gate_proj`` + ``up_proj``)."""

    @staticmethod
    def forward(ctx, x, w1, w2, resq: bool, cache_slot=None):
        return _merged_fwd_core(ctx, x, (w1, w2), resq, cache_slot)

    @staticmethod
    def backward(ctx, dy1, dy2):
        dx, dw1, dw2 = _merged_bwd_core(ctx, (dy1, dy2))
        return dx, dw1, dw2, None, None


class MXFP4Merged3Linear(torch.autograd.Function):
    """Fused 3-way shared-input MXFP4 linear (e.g. ``q_proj`` + ``k_proj`` + ``v_proj``)."""

    @staticmethod
    def forward(ctx, x, w1, w2, w3, resq: bool, cache_slot=None):
        return _merged_fwd_core(ctx, x, (w1, w2, w3), resq, cache_slot)

    @staticmethod
    def backward(ctx, dy1, dy2, dy3):
        dx, dw1, dw2, dw3 = _merged_bwd_core(ctx, (dy1, dy2, dy3))
        return dx, dw1, dw2, dw3, None, None
