"""MoE expert ResQ (residual-corrected MXFP4 A4W4) for training and rollout.

The recipe (aligned with MoEResQ, arXiv 2611.04376, and the dense Qwen3-8B chain):

  Y = Q(X) Q(W)^T + Q(dX) Q(W)^T,   dX = X - dQ(Q(X))

applied to *every* expert linear (FC1 and FC2) on BOTH sides, so that rollout and
training evaluate the same function and the router sees the same perturbation.
Both Q's are ``dynamic_mxfp4_quant(scaling_mode="even")`` (E2M1 + E8M0, 1x32), the
quantizer ATOM's ``mxfp4_quant``, Sonic's ``quantize_grouped_activation`` and the dense
``mxfp4.quantize`` all share; the weight packs are produced by the same call, so the FP4
weights are bit-identical on the two sides.

The GEMM is linear in the activation, so ResQ needs no new kernel: quantize ``X`` and the
residual once with the fused dense kernel (``resq_quantize`` -> stacked ``[Q(X); Q(dX)]``)
and run the SAME grouped FP4 GEMM twice, summing the outputs. (A single dual-A kernel that
reads W once is the later optimisation; the math does not change.)

Two installers, one per side:

* ``install_atom_expert_resq()``  -- ATOM rollout. Forces the ``Mxfp4MoEMethod`` activation
  quant to FP4 (online quantization leaves it at bf16, i.e. a16w4) and replaces the
  general-path SiLU a4w4 body of ``triton_kernel_fused_experts`` with the ResQ version.
* ``install_sonic_expert_resq()`` -- training. Replaces the forward of AITER's
  ``_PreRoutedMXFP4`` with the ResQ forward; backward is the stock Sonic backward (STE: the
  residual carries no activation gradient, as in the dense chain), with bf16 Wgrad.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

_ATOM_INSTALLED = False
_SONIC_INSTALLED = False


def resq_split(x: torch.Tensor):
    """``((Q(x)), (Q(x - dQ(Q(x)))))`` as two ``(packed, scale)`` pairs, from one fused kernel."""
    from lumenrl.quantization.mxfp4_kernels import resq_quantize

    x = x.contiguous()
    m = x.shape[0]
    packed, scale = resq_quantize(x)  # [2M, K/2], [2M, K/32]
    return (packed[:m], scale[:m]), (packed[m:], scale[m:])


# ----------------------------------------------------------------------------------
# ATOM (rollout)
# ----------------------------------------------------------------------------------
def install_atom_expert_resq(resq: bool = True) -> bool:
    """Make ATOM's MXFP4 MoE experts run A4W4 (+ResQ). Idempotent; call before the model is built."""
    global _ATOM_INSTALLED
    if _ATOM_INSTALLED:
        return True
    import atom.model_ops.fused_moe_triton as fmt
    import atom.model_ops.moe as am

    # 1) activation precision: online quantization leaves a_quant_dtype unset -> bf16 -> a16w4.
    #    Mxfp4MoEMethod fixes the weight-scale swizzle from act_quant at construction, so this
    #    has to be in place before the layers are built.
    fp4 = am.MoEActivationQuant.FP4
    am.MoEActivationQuant.from_model_config = staticmethod(lambda _a_quant_dtype: fp4)

    from importlib import import_module

    dual = getattr(import_module("aiter.fused_moe"), "LUMENRL_DUAL_PLANE", False)
    if os.environ.get("ATOM_USE_TRITON_MOE") == "0":
        if bool(dual) != resq:
            raise RuntimeError("ATOM fused A4W4 ResQ requires the matching build_flydsl_resq.py overlay; "
                               "use stock AITER only for plain A4W4")
        if dual and os.environ.get("AITER_FLYDSL_AOT_CACHE") != "0":
            raise RuntimeError("Set AITER_FLYDSL_AOT_CACHE=0 before starting ATOM with the ResQ overlay")
        logger.info("ATOM AITER FlyDSL fused A4W4: dual-plane ResQ=%s", dual)
        _ATOM_INSTALLED = True
        return True

    orig = fmt.triton_kernel_fused_experts

    def triton_kernel_fused_experts_resq(
        output_tensor, hidden_states, w1, w2, routing_data, gather_indx, scatter_indx, topk,
        activation=None, w13_scale=None, w2_scale=None, w13_swizzle_layout=None,
        w2_swizzle_layout=None, a13_scale=None, a2_scale=None, w1_bias=None, w2_bias=None,
        swiglu_alpha=1.702, swiglu_limit=7.0, apply_router_weight_on_input=False,
        global_num_experts=-1, expert_map=None, intermediate_cache=None, act_quant=None,
        use_triton_gfx1250_silu=False, gate_valid=None, preshuffled=None, y_out=None,
        ep_scatter=None, x_scale=None,
    ):
        from aiter import ActivationType

        general_silu_a4w4 = (
            act_quant == am.MoEActivationQuant.FP4
            and (activation is None or activation == ActivationType.Silu)
            and not use_triton_gfx1250_silu
            and x_scale is None
            and y_out is None
            and ep_scatter is None
        )
        if not general_silu_a4w4:
            return orig(
                output_tensor, hidden_states, w1, w2, routing_data, gather_indx, scatter_indx, topk,
                activation if activation is not None else ActivationType.Silu,
                w13_scale, w2_scale, w13_swizzle_layout, w2_swizzle_layout, a13_scale, a2_scale,
                w1_bias, w2_bias, swiglu_alpha, swiglu_limit, apply_router_weight_on_input,
                global_num_experts, expert_map, intermediate_cache, act_quant,
                use_triton_gfx1250_silu, gate_valid, preshuffled, y_out, ep_scatter, x_scale,
            )

        M, K = hidden_states.shape[-2:]
        N = w1.shape[-1]
        gammas = routing_data.gate_scal if routing_data else None

        # NOTE: ATOM's own general-path a4w4 branch passes (bias, routing_data) positionally in the
        # a8w4 layout, which lands them in (gather_indx, scatter_indx) of moe_gemm_a4w4 and then
        # collides with the gather_indx keyword -> TypeError. Everything here is keyword-addressed.
        # ---- FC1 : Y1 = Q(X) W1^T + Q(dX) W1^T   (no activation inside the GEMM) ----
        if resq:
            (xp, xs), (rp, rs) = resq_split(hidden_states)
        else:
            xp, xs = fmt.mxfp4_quant(hidden_states)
        kw1 = dict(
            routing_data=routing_data, gather_indx=gather_indx,
            gammas=gammas if apply_router_weight_on_input else None,
            swizzle_mx_scale=w13_swizzle_layout, apply_swiglu=False,
        )
        raw = fmt.moe_gemm_a4w4(xp, w1, xs, w13_scale, bias=w1_bias, **kw1)
        if resq:
            raw = raw + fmt.moe_gemm_a4w4(rp, w1, rs, w13_scale, bias=None, **kw1)

        half_n = N // 2
        interm = torch.empty((M * topk, half_n), device=hidden_states.device, dtype=hidden_states.dtype)
        fmt.fused_clamp_act_mul(
            raw.view(M * topk, N), out=interm, swiglu_limit=swiglu_limit,
            activation="silu", dtype_quant=None,
        )

        # ---- FC2 : Y2 = Q(A) W2^T + Q(dA) W2^T ----
        if resq:
            (ap, as_), (arp, ars) = resq_split(interm)
        else:
            ap, as_ = fmt.mxfp4_quant(interm)
        kw2 = dict(
            routing_data=routing_data, scatter_indx=scatter_indx,
            gammas=None if apply_router_weight_on_input else gammas,
            swizzle_mx_scale=w2_swizzle_layout,
        )
        out = fmt.moe_gemm_a4w4(ap, w2, as_, w2_scale, bias=w2_bias, **kw2)
        if resq:
            out = out + fmt.moe_gemm_a4w4(arp, w2, ars, w2_scale, bias=None, **kw2)
        return out

    fmt.triton_kernel_fused_experts = triton_kernel_fused_experts_resq
    _ATOM_INSTALLED = True
    logger.info("ATOM MoE experts: A4W4%s installed (general SiLU path, keyword-addressed)", " + ResQ" if resq else "")
    return True


# ----------------------------------------------------------------------------------
# Sonic (training)
# ----------------------------------------------------------------------------------
def install_sonic_expert_resq() -> bool:
    """Replace ``_PreRoutedMXFP4.forward`` (AITER Sonic) with the ResQ forward. Idempotent."""
    global _SONIC_INSTALLED
    if _SONIC_INSTALLED:
        return True
    from aiter.ops.triton.moe import sonic_mxfp4 as sm

    dual = os.environ.get('LUMENRL_SONIC_DUAL_A') == '1'
    cls = sm._PreRoutedMXFP4
    orig_forward = cls.forward

    def resq_forward(
        ctx, x, scores, w1, w2, counts, device_counts, recipe, packed, wgrad_mode, main_grads, wgrad_backend,
    ):
        if recipe != "a4w4" or wgrad_mode != "bf16":
            return orig_forward(
                ctx, x, scores, w1, w2, counts, device_counts, recipe, packed, wgrad_mode,
                main_grads, wgrad_backend,
            )
        fwd_format, bwd_format = sm.RECIPES[recipe]
        _e, h, j = w1.shape
        i = j // 2
        shared_family = sm._FAMILY[bwd_format] == sm._FAMILY[fwd_format]
        meta, offsets = sm._metadata(
            counts, x.device, ((j, h), (h, i)), sm._FAMILY[fwd_format],
            device_counts=device_counts, extra_ns=(i,) if shared_family else (),
        )
        bwd_meta = meta if shared_family else sm._metadata(
            counts, x.device, ((i, h), (h, j)), sm._FAMILY[bwd_format], offsets
        )[0]
        if packed is None:
            packed = sm.pack_pre_routed_weights(w1, w2)
        w1_t, w2_t, _w1_p, _w2_p = packed

        def gmm(a_bf16, wt, quant, residual=None):
            return sm.grouped_mxfp4_weight_gemm(
                a_bf16, wt[0], wt[1], counts, activation_format=fwd_format,
                metadata=meta, quantized_activation=quant,
                **({'residual': residual} if dual else {}),
            )

        # FC1: Q(X)W1 + Q(dX)W1
        qx, qr = resq_split(x)
        h1 = gmm(x, w1_t, qx, qr)
        if not dual:
            h1 = h1 + gmm(x, w1_t, qr)
        a = sm.activation_fwd(h1, i, "swiglu", concat_layout=True)
        # FC2: Q(A)W2 + Q(dA)W2
        qa, qar = resq_split(a)
        y = gmm(a, w2_t, qa, qar)
        if not dual:
            y = y + gmm(a, w2_t, qar)

        ctx.counts, ctx.recipe, ctx.packed = counts, recipe, packed
        ctx.bwd_meta, ctx.offsets = bwd_meta, offsets
        ctx.wgrad_mode, ctx.main_grads = wgrad_mode, main_grads
        ctx.wgrad_backend = wgrad_backend
        ctx.wgrad_meta = None
        ctx.dual_quant_mode = sm._resolve_dual_quant_mode(wgrad_mode)
        ctx.wgrad_xp, ctx.wgrad_ap = None, None
        ctx.wgrad_x_ready, ctx.wgrad_a_ready = None, None
        ctx.save_for_backward(x, scores, w1, w2, h1, a, y)
        return sm._routed_weight(y, scores)

    cls.forward = staticmethod(resq_forward)
    _SONIC_INSTALLED = True
    logger.info("Sonic MoE experts: ResQ forward installed (bf16 Wgrad, STE backward)")
    return True


__all__ = ["resq_split", "install_atom_expert_resq", "install_sonic_expert_resq"]
