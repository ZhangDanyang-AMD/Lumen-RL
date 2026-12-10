"""Shared ResQ dense + weight-residual forward correction (detached residual).

The rollout experiment native_resq_dense_wres validated this forward as the best
MLP-compliant recipe (26/448 vs 12/448 plain W1x32). This module reproduces the
exact forward numerics for BOTH the actor (FSDP2) and the ATOM sampler.

Per projection (layers in scope):
    main       = Q(x) @ W_fp4                          # native FP4 (caller computes)
    act_corr   = Q(x - decode(Q(x))) @ W_fp4           # activation-residual FP4 GEMM
    w_corr     = decode(Q(x)) @ (W_bf16 - decode(W_fp4))  # weight-residual BF16 GEMM
    y          = main + act_corr + w_corr

The actor adds (act_corr + w_corr) as a DETACHED residual: the forward value is
the full ResQ+wres, but the backward keeps the proven plain-FP4 main path only
(STE on the residual terms). This is justified in RL because policy evaluation
(log-probs / IS ratios / KL / advantages) uses the accurate forward while the
dominant gradient direction comes from the main term.
"""
from __future__ import annotations

import os
import torch

# MXFP4 E2M1 decode LUT (matches tools/local_replay.decode exactly).
_LUT = torch.tensor(
    [0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6],
    dtype=torch.float32,
)
# Per-device cached LUT. Moving a CPU tensor to device inside the forward does a
# host->device copy that CUDA-graph capture forbids; cache it once per device.
_LUT_DEV: dict = {}


def _lut(device) -> torch.Tensor:
    t = _LUT_DEV.get(device)
    if t is None:
        t = _LUT.to(device)
        _LUT_DEV[device] = t
    return t


def enabled() -> bool:
    return os.environ.get("LUMENRL_W1_RESQ_WRES", "0") == "1"


def decode_mxfp4(p: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Dequantize packed MXFP4 (E2M1 nibbles + per-32-col E8M0 scale) to BF16."""
    p = p.view(torch.uint8)
    s = s.view(torch.uint8)
    codes = torch.empty((p.shape[0], p.shape[1] * 2), dtype=torch.uint8, device=p.device)
    codes[:, ::2] = p & 15
    codes[:, 1::2] = p >> 4
    lut = _lut(p.device)
    return (lut[codes.long()] * torch.exp2(s.float() - 127).repeat_interleave(32, dim=1)).to(torch.bfloat16)


def _fp4_gemm(p: torch.Tensor, s: torch.Tensor, w_packed: torch.Tensor,
              w_scale: torch.Tensor, n_out: int) -> torch.Tensor:
    """Native FP4 GEMM matching tools/native_residual_controls.packed_mm.

    Uses ATOM's gemm_afp4wfp4 (same AITER kernel the sampler validation used) so
    the actor residual is bit-for-bit consistent with the rollout recipe.
    """
    from atom.model_ops import linear
    m = p.shape[0]
    rows = (m + 31) // 32 * 32
    out = torch.empty((rows, n_out), device=p.device, dtype=torch.bfloat16)
    y = linear.gemm_afp4wfp4(
        p.view(torch.uint8), w_packed.view(torch.uint8),
        s.view(torch.uint8), w_scale.view(torch.uint8),
        torch.bfloat16, out,
    )
    return y[:m]


def resq_wres_residual(
    x_2d: torch.Tensor,
    packed_weight: torch.Tensor,
    packed_scale: torch.Tensor,
    weight_bf16: torch.Tensor,
) -> torch.Tensor:
    """Compute (act_corr + w_corr) for ResQ dense + weight residual.

    Args:
        x_2d:         [M, K] BF16 activation (already flattened to 2D).
        packed_weight:[N, K//2] uint8 packed FP4 weight.
        packed_scale: [N, K//32] uint8 E8M0 weight scale.
        weight_bf16:  [N, K] BF16 original (master) weight.
    Returns:
        [M, N] BF16 residual = act_corr + w_corr.
    """
    from w1_shared_recipe import quantize_activation
    n_out = weight_bf16.shape[0]
    # Q(x) and decode(Q(x))
    px, sx = quantize_activation(x_2d)
    xd = decode_mxfp4(px, sx)
    # activation residual: Q(x - xd) @ W_fp4  (native FP4)
    delta = (x_2d - xd).to(torch.bfloat16)
    pr, sr = quantize_activation(delta)
    act_corr = _fp4_gemm(pr, sr, packed_weight, packed_scale, n_out)
    # weight residual: decode(Q(x)) @ (W_bf16 - decode(W_fp4))  (BF16 GEMM)
    w_decoded = decode_mxfp4(packed_weight, packed_scale)
    w_err = (weight_bf16.to(torch.float32) - w_decoded.to(torch.float32)).to(torch.bfloat16)
    w_corr = torch.nn.functional.linear(xd, w_err)
    return (act_corr.to(torch.float32) + w_corr.to(torch.float32)).to(torch.bfloat16)


def resq_wres_residual_precomputed(
    x_2d: torch.Tensor,
    packed_weight: torch.Tensor,
    packed_scale: torch.Tensor,
    weight_error: torch.Tensor,
) -> torch.Tensor:
    """Same as resq_wres_residual but with a PRE-COMPUTED weight error.

    weight_error = W_bf16 - decode(W_fp4), cached once at weight load/refit so
    the per-token decode path never dequantizes the full weight. This is the
    sampler-critical variant (token-by-token generation).
    """
    from w1_shared_recipe import quantize_activation
    n_out = weight_error.shape[0]
    px, sx = quantize_activation(x_2d)
    xd = decode_mxfp4(px, sx)
    delta = (x_2d - xd).to(torch.bfloat16)
    pr, sr = quantize_activation(delta)
    act_corr = _fp4_gemm(pr, sr, packed_weight, packed_scale, n_out)
    w_corr = torch.nn.functional.linear(xd, weight_error)
    return (act_corr.to(torch.float32) + w_corr.to(torch.float32)).to(torch.bfloat16)


def wres_fp4() -> bool:
    return os.environ.get("LUMENRL_W1_WRES_FP4", "0") == "1"


def act_only() -> bool:
    """ResQ dense: keep only the activation residual (act_corr), drop w_corr.

    The detached act_corr has ~0 activation-gradient under STE, so its detach
    does NOT bias the dgrad (unlike w_corr). dgrad stays identical to plain
    W1x32, so training is as stable as the plain recipe while gaining act_corr
    forward quality (rollout 17/448 vs plain 12/448).
    """
    return os.environ.get("LUMENRL_W1_RESQ_ACT_ONLY", "0") == "1"


def act_only_residual(
    x_2d: torch.Tensor,
    packed_weight: torch.Tensor,
    packed_scale: torch.Tensor,
    n_out: int,
) -> torch.Tensor:
    """ResQ dense activation residual only: Q(x - decode(Q(x))) @ W_fp4."""
    from w1_shared_recipe import quantize_activation
    px, sx = quantize_activation(x_2d)
    xd = decode_mxfp4(px, sx)
    delta = (x_2d - xd).to(torch.bfloat16)
    pr, sr = quantize_activation(delta)
    return _fp4_gemm(pr, sr, packed_weight, packed_scale, n_out)


# ---------------------------------------------------------------------------
# HIP fused kernel: one kernel replaces 6 Python ops before the GEMM
# ---------------------------------------------------------------------------
_USE_HIP_FUSED = os.environ.get("LUMEN_RESQ_HIP_FUSED", "1") == "1"
_HIP_FUSED_AVAILABLE: bool | None = None  # lazy probe


def _try_hip_fused() -> bool:
    """Probe once whether the compiled HIP kernel is loadable."""
    global _HIP_FUSED_AVAILABLE
    if _HIP_FUSED_AVAILABLE is not None:
        return _HIP_FUSED_AVAILABLE
    if not _USE_HIP_FUSED:
        _HIP_FUSED_AVAILABLE = False
        return False
    try:
        from kernels.resq_fused_quant import resq_fused_quant  # noqa: F401
        _HIP_FUSED_AVAILABLE = True
    except Exception as e:
        import sys
        print(f"[w1_resq_wres] HIP fused kernel unavailable, using Python fallback: {e}",
              file=sys.stderr, flush=True)
        _HIP_FUSED_AVAILABLE = False
    return _HIP_FUSED_AVAILABLE


def main_plus_act_fused(
    x_2d: torch.Tensor,
    packed_weight: torch.Tensor,
    packed_scale: torch.Tensor,
    n_out: int,
    *,
    _cat_p: torch.Tensor | None = None,
    _cat_s: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused main + act_corr in a SINGLE native FP4 GEMM (reads W once).

    Stacks [Q(x); Q(x - decode(Q(x)))] along the row dim into one [2M, K]
    operand, runs one gemm_afp4wfp4 against W_fp4 (loaded once), then splits
    and sums the two halves. Numerically identical to main + act_only_residual
    but with ~half the weight memory traffic on the memory-bound decode path.

    When LUMEN_RESQ_HIP_FUSED=1 (default) and the compiled kernel is available,
    the quant→decode→sub→requant→cat chain runs as a single HIP kernel launch
    instead of 6 separate Python/CUDA operations.

    _cat_p / _cat_s: optional pre-allocated buffers for CUDA-graph safety.
    """
    m = x_2d.shape[0]

    if _try_hip_fused():
        # ---- HIP fused path: one kernel + one GEMM ----
        from kernels.resq_fused_quant import (
            resq_fused_quant, resq_fused_quant_inplace,
        )
        if _cat_p is not None and _cat_s is not None:
            resq_fused_quant_inplace(x_2d, _cat_p, _cat_s)
            cat_p, cat_s = _cat_p, _cat_s
        else:
            cat_p, cat_s = resq_fused_quant(x_2d)
    else:
        # ---- Python fallback: 6 separate ops ----
        from w1_shared_recipe import quantize_activation
        px, sx = quantize_activation(x_2d)
        xd = decode_mxfp4(px, sx)
        delta = (x_2d - xd).to(torch.bfloat16)
        pr, sr = quantize_activation(delta)
        cat_p = torch.cat([px.view(torch.uint8), pr.view(torch.uint8)], dim=0).contiguous()
        cat_s = torch.cat([sx.view(torch.uint8), sr.view(torch.uint8)], dim=0).contiguous()

    y = _fp4_gemm(cat_p, cat_s, packed_weight, packed_scale, n_out)
    return (y[:m].to(torch.float32) + y[m:2 * m].to(torch.float32)).to(torch.bfloat16)


def quantize_weight_error_fp4(weight_error: torch.Tensor):
    """Pack the BF16 weight-quant error as MXFP4 (per-row 1x32) for a fast
    FP4 w_corr GEMM. The error is a small correction; FP4 keeps most of it."""
    from w1_shared_recipe import quantize_weight
    return quantize_weight(weight_error.contiguous())


def resq_wres_residual_fp4(
    x_2d: torch.Tensor,
    packed_weight: torch.Tensor,
    packed_scale: torch.Tensor,
    werr_packed: torch.Tensor,
    werr_scale: torch.Tensor,
) -> torch.Tensor:
    """All-FP4 ResQ+wres residual: w_corr uses an FP4-packed weight error and
    reuses Q(x) (xd approx), so all three GEMMs are native FP4. ~4x less memory
    traffic for w_corr than the BF16 variant; small extra quantization error.
    """
    from w1_shared_recipe import quantize_activation
    n_out = werr_packed.shape[0]
    px, sx = quantize_activation(x_2d)
    xd = decode_mxfp4(px, sx)
    delta = (x_2d - xd).to(torch.bfloat16)
    pr, sr = quantize_activation(delta)
    act_corr = _fp4_gemm(pr, sr, packed_weight, packed_scale, n_out)
    # w_corr = Q(x) @ W_err_fp4  (reuse Q(x); xd ~= decode(Q(x)))
    w_corr = _fp4_gemm(px, sx, werr_packed, werr_scale, n_out)
    return (act_corr.to(torch.float32) + w_corr.to(torch.float32)).to(torch.bfloat16)


class MXFP4ResQDenseFunction(torch.autograd.Function):
    """Fused main+act_corr forward (W read once) with original FP4 backward.

    Forward: main_plus_act_fused([Q(x); Q(delta)] @ W, single GEMM)
    Backward dgrad: Q_sr(grad) @ W.T (saved dual-quantized W.T)
    Backward wgrad: Q_sr(grad).T @ decode_transpose(Q(x))

    All GEMMs use gemm_afp4wfp4 (basic AITER kernel, no ASM/preshuffle since
    W1 path disables them). Backward exactly matches Lumen's _mxfp4_backward_core
    for the W1 no-Hadamard path.
    """

    @staticmethod
    def forward(ctx, input, weight_bf16, packed_weight, packed_scale, n_out):
        x_2d = input.reshape(-1, input.shape[-1]).contiguous()
        from w1_shared_recipe import quantize_activation
        # Fused forward: W read once
        output = main_plus_act_fused(x_2d, packed_weight, packed_scale, n_out)
        # Quantize x for backward (same quantizer as main)
        px, sx = quantize_activation(x_2d)
        # W.T for dgrad backward: use dual-quant cache if available,
        # otherwise quantize the transpose on the fly.
        wt_cached = getattr(packed_weight, '_mxfp4_wt_cached', None)
        if wt_cached is not None:
            wt_data, wt_scale = wt_cached
        else:
            wt_data, wt_scale = quantize_activation(weight_bf16.t().contiguous())
        ctx.save_for_backward(
            px.view(torch.uint8), sx.view(torch.uint8),
            wt_data.view(torch.uint8), wt_scale.view(torch.uint8),
        )
        ctx.n_out = n_out
        ctx.k_in = input.shape[-1]
        ctx.input_shape = input.shape
        ctx.weight_needs_grad = weight_bf16.requires_grad
        return output.reshape(*input.shape[:-1], n_out)

    @staticmethod
    def backward(ctx, grad_output):
        from aiter.ops.triton.quant import dynamic_mxfp4_quant
        px, sx, wt_data, wt_scale = ctx.saved_tensors
        grad_flat = grad_output.reshape(-1, ctx.n_out).contiguous().to(torch.bfloat16)
        m = grad_flat.shape[0]
        # Pad M to block 32 if needed
        if m % 32:
            pad = 32 - (m % 32)
            grad_flat = torch.nn.functional.pad(grad_flat, (0, 0, 0, pad))
            px = torch.nn.functional.pad(px, (0, 0, 0, pad))
            sx = torch.nn.functional.pad(sx, (0, 0, 0, pad))
        # dgrad: Q_sr(grad) @ W.T → gemm(grad_fp4, wt_fp4) = grad @ wt.T = grad @ W
        grad_fp4, grad_scale = dynamic_mxfp4_quant(grad_flat, scaling_mode='even', use_sr=True)
        grad_input = _fp4_gemm(
            grad_fp4.view(torch.uint8), grad_scale.view(torch.uint8),
            wt_data, wt_scale, ctx.k_in,
        )[:m].reshape(ctx.input_shape)
        # wgrad: Q_sr(grad).T @ decode(Q(x))
        grad_weight = None
        if ctx.weight_needs_grad:
            xd = decode_mxfp4(px, sx)[:m]  # (M, K) BF16
            grad_weight = grad_output.reshape(-1, ctx.n_out)[:m].to(torch.bfloat16).t() @ xd  # (N, K)
        return grad_input, grad_weight, None, None, None


def add_detached_residual(
    main_out: torch.Tensor,
    x: torch.Tensor,
    weight_bf16: torch.Tensor,
    packed_weight: torch.Tensor | None = None,
    packed_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return main_out + detached(act_corr + w_corr), reshaped to main_out.

    Backward flows only through main_out (residual is computed under no_grad);
    forward value is the full ResQ+wres recipe. If packed_weight/scale are not
    given they are re-derived from weight_bf16 with the deterministic Even/RTN
    W1x32 quantizer (identical to the main path's forward operand).
    """
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    with torch.no_grad():
        if packed_weight is None or packed_scale is None:
            from w1_shared_recipe import quantize_weight
            packed_weight, packed_scale = quantize_weight(weight_bf16.contiguous())
        if act_only():
            # ResQ dense: activation residual only (detach does not bias dgrad).
            residual = act_only_residual(x_2d, packed_weight, packed_scale, weight_bf16.shape[0])
        elif wres_fp4():
            # All-FP4 fast path (actor matches sampler when WRES_FP4=1).
            w_dec = decode_mxfp4(packed_weight, packed_scale)
            w_err = (weight_bf16.float() - w_dec.float()).to(torch.bfloat16)
            werr_packed, werr_scale = quantize_weight_error_fp4(w_err)
            residual = resq_wres_residual_fp4(x_2d, packed_weight, packed_scale, werr_packed, werr_scale)
        else:
            residual = resq_wres_residual(x_2d, packed_weight, packed_scale, weight_bf16)
    residual = residual.reshape(main_out.shape)
    return main_out + residual
