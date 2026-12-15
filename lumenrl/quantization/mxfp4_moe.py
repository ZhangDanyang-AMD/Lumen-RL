"""Route Megatron-Core MoE experts through PR#39 Sonic MXFP4 grouped GEMMs for RL.

Why this module exists (the FP8 vs FP4 asymmetry)
-------------------------------------------------
FP8 MoE RL needs no expert code: TransformerEngine quantizes every GEMM --
including the MoE expert FC1/FC2 -- inside Megatron's ``MoELayer``, driven purely
by the ``TransformerConfig`` FP8 fields (see ``megatron_native_engine._fp8_kwargs``).

MXFP4 has no TE grouped/batched GEMM. So the experts themselves are swapped for
``lumen.modules.sonic_moe.SonicMoEExperts`` (PR#39), which run the AITER pre-routed
MXFP4 grouped GEMM + SwiGLU + routed-weight multiply and their backward. The router,
token dispatch and combine stay Megatron/MORI, so R3 Rollout Routing Replay (which
hooks the router) is unaffected.

Call order in the engine
-------------------------
1. ``apply_mxfp4_moe_training(model, ...)`` AFTER the HF/dist weights are loaded onto
   the plain Megatron experts and BEFORE the DDP wrapper, so the new stacked w1/w2
   Parameters get bucketed by the distributed optimizer. The Sonic adapter reads the
   already-loaded bf16 expert weights and keeps them as bf16 masters; MXFP4 packing
   happens per-forward (cached per optimizer step).
2. ``install_mxfp4_moe_pack_cache(model, optimizer)`` AFTER the optimizer is built, to
   enable per-optimizer-step generation invalidation of the packed-weight cache. On the
   forward-only path (no optimizer) install with ``optimizer=None`` -> fresh pack.

Masters stay bf16, so the rollout weight sync is unchanged (it still ships bf16 /
existing-recipe expert weights to vLLM/ATOM).
"""

from __future__ import annotations

import logging
import os

import torch.nn as nn

logger = logging.getLogger(__name__)

# Mirror lumen.config.EXPERT_RECIPES (validated again inside replace_megatron_moe_experts).
SONIC_EXPERT_RECIPES = ("bf16", "w4a16", "a4w4", "a8w4", "a8w4f")

# PR#39 env defaults that the Sonic path expects. Set as defaults only (setdefault),
# so a launch script / config can still override any of them.
_SONIC_ENV_DEFAULTS = {
    "SONIC_MOE_GEMM_BACKEND": "triton",          # the adapter hard-requires this
    "SONIC_MOE_PACK_CACHE": "1",
    "R80_CACHE_GENERATION": "1",
    "R80_DUAL_WEIGHT_PACK": "1",
    "LUMEN_MORI_PRESYNC_PACK": "1",
    "SONIC_MOE_BF16_WGRAD_MAIN_GRAD": "1",        # a4w4 wgrad into bf16 main_grad
    "SONIC_MOE_MXFP4_WGRAD": "0",                 # native mxfp4 wgrad off by default
}

_MORI_CURRENT_STREAM_PATCHED = False


def _apply_sonic_env_defaults() -> None:
    for key, value in _SONIC_ENV_DEFAULTS.items():
        os.environ.setdefault(key, value)


def _install_mori_current_stream_once() -> bool:
    """Run MORI dispatch/combine on the current stream (PR#39 reference behaviour).

    With Megatron's default communication-stream path the first SonicMoE step does
    not finish. No-op when Megatron's MoE token dispatcher has no ``_MoriManager``
    (e.g. the alltoall/flex dispatcher), so it is safe to call unconditionally.
    """
    global _MORI_CURRENT_STREAM_PATCHED
    if _MORI_CURRENT_STREAM_PATCHED:
        return True
    try:
        from megatron.core.transformer.moe.token_dispatcher import _MoriManager
    except Exception as exc:  # pragma: no cover - depends on megatron build
        logger.info("MXFP4 MoE: no _MoriManager (%s); skipping current-stream patch", exc)
        return False
    import functools

    def _on_current_stream(method):
        @functools.wraps(method)
        def wrapped(self, hidden_states, async_finish=True, allocate_on_comm_stream=True):
            return method(self, hidden_states, False, False)

        return wrapped

    _MoriManager.dispatch = _on_current_stream(_MoriManager.dispatch)
    _MoriManager.combine = _on_current_stream(_MoriManager.combine)
    _MORI_CURRENT_STREAM_PATCHED = True
    logger.info("MXFP4 MoE: patched _MoriManager dispatch/combine onto the current stream")
    return True


def _decoder_layers(model: nn.Module) -> list:
    return list(getattr(getattr(model, "decoder", None), "layers", []) or [])


def apply_mxfp4_moe_training(
    model: nn.Module,
    *,
    expert_recipe: str,
    attn_linear_recipe: str | None = None,
    num_last_layers_bf16: int = 0,
    mori_current_stream: bool = True,
    moe_resq: bool = False,
    bf16_modules: tuple[str, ...] = (),
) -> int:
    """Swap Megatron ``MoELayer.experts`` for Sonic MXFP4 experts; return count swapped.

    ``expert_recipe`` is one of ``SONIC_EXPERT_RECIPES``. ``num_last_layers_bf16`` keeps
    the trailing N decoder layers in bf16 (experts + attention), mirroring the dense
    recipe's bf16 tail. The MoE router is never quantized here (only the expert GEMMs and,
    when ``attn_linear_recipe`` is set and the linears are patchable, the attention
    qkv/proj projections). ``attn_linear_recipe`` requires Megatron *local-spec*
    ColumnParallel/RowParallel linears; TE-spec (fused) attention is skipped with a warning.
    """
    recipe = str(expert_recipe or "").strip()
    if recipe not in SONIC_EXPERT_RECIPES:
        raise ValueError(
            f"expert_recipe={recipe!r} is not one of {SONIC_EXPERT_RECIPES}"
        )
    _apply_sonic_env_defaults()
    if moe_resq and recipe == "a4w4":
        # MoEResQ recipe: the SAME residual-corrected A4W4 on the experts that the rollout runs
        # (FC1 and FC2), so training and rollout evaluate one function and route identically.
        from lumenrl.quantization.mxfp4_moe_resq import install_sonic_expert_resq

        install_sonic_expert_resq()

    from lumen.modules.sonic_moe import replace_megatron_moe_experts

    # bf16 tail: the trailing N layers stay NATIVE Megatron (experts + attention),
    # which is the true bf16 reference. We hide them from model.decoder.layers while
    # swapping, so replace_megatron_moe_experts / the attention installer only touch
    # layers [0, cutoff). (Flipping a swapped expert to precision_recipe='bf16' is NOT
    # used: the Sonic bf16 path needs aiter moe.sonicmoe, absent in a4w4-only builds.)
    decoder = getattr(model, "decoder", None)
    layers_full = getattr(decoder, "layers", None) if decoder is not None else None
    n_bf16 = max(0, int(num_last_layers_bf16))
    L = len(layers_full) if (layers_full is not None and hasattr(layers_full, "__len__")) else 0
    hide = decoder is not None and L > 0 and 0 < n_bf16 < L
    cutoff = (L - n_bf16) if hide else L
    attn = str(attn_linear_recipe or "").strip()

    if hide:
        decoder.layers = type(layers_full)(list(layers_full)[:cutoff])
    try:
        try:
            # pr39-head signature
            n = replace_megatron_moe_experts(model, precision_recipe=recipe)
        except TypeError:
            # newer lumen: replace(model) only, recipe set on the adapters afterwards
            n = replace_megatron_moe_experts(model)
            for _m in model.modules():
                if type(_m).__name__ == "SonicMoEExperts":
                    _m.precision_recipe = recipe
        if n == 0:
            raise RuntimeError(
                "apply_mxfp4_moe_training found no Megatron MoELayer.experts to replace; "
                "is this actually a MoE model built with the Megatron MoE spec?"
            )
        attn_count = 0
        if attn and attn != "bf16":
            attn_count = _install_attn_linears(model, attn, bf16_modules)
    finally:
        if hide:
            decoder.layers = layers_full

    if mori_current_stream:
        _install_mori_current_stream_once()

    logger.info(
        "apply_mxfp4_moe_training: experts->Sonic recipe=%s (%d layers swapped, last %d "
        "layers native bf16), attn_linear_recipe=%s (%d linears patched), router unquantized",
        recipe, n, n_bf16 if hide else 0, attn or "bf16", attn_count,
    )
    return n


_LOCAL_LINEARS = ("ColumnParallelLinear", "RowParallelLinear")
_TE_LINEARS = ("TELayerNormColumnParallelLinear", "TERowParallelLinear")
_ATTN_WRAPPABLE = _TE_LINEARS + _LOCAL_LINEARS


def _install_attn_linears(model: nn.Module, recipe: str, bf16_modules: tuple[str, ...]) -> int:
    """Route attention qkv/proj through MXFP4 a4w4 on the visible decoder layers.

    Dispatches on the linear type: Megatron local-spec Column/RowParallelLinear use
    PR#39's ``install_mxfp4_attention_linears``; the RL engine's TE (fused) spec
    (TELayerNormColumnParallelLinear / TERowParallelLinear) uses the TE wrapper below.
    """
    os.environ.setdefault("LUMEN_ATTN_LINEAR_RECIPE", recipe)
    layers = _decoder_layers(model)
    kinds = sorted({
        type(getattr(getattr(layer, "self_attention", None), name, None)).__name__
        for layer in layers[:1]
        for name in ("linear_qkv", "linear_proj")
    })
    logger.info("MXFP4 MoE: attention linear types (layer 0): %s", kinds)
    # TE-fused AND local-spec linears both go through the dense chain's MXFP4Linear (ResQ), so the
    # actor's attention matches the rollout's MXFP4ModelRunner. (PR#39's local-spec installer is a
    # plain a4w4 without ResQ.)
    if any(k in _ATTN_WRAPPABLE for k in kinds):
        return _install_te_mxfp4_attention(model, bf16_modules)
    if bf16_modules:
        raise ValueError('Cannot honor MXFP4 projection exclusions on unsupported attention linears')
    try:
        from lumen.modules.mxfp4_attention_linear import install_mxfp4_attention_linears

        return install_mxfp4_attention_linears(model)
    except Exception as exc:
        logger.warning("MXFP4 MoE: attention qkv/proj NOT quantized (%s)", exc)
        return 0


def _resolve_attn_linear_op():
    """Prefer the dense Qwen3-8B RL op (ResQ + FP4 Hadamard backward); fall back to PR#39.

    Returns ``(kind, callable_or_fns)`` where kind is 'dense' (MXFP4Linear with ResQ) or
    'sonic' (PR#39 ``_MXFP4LinearFn`` + pack cache). The dense op reuses
    ``lumenrl.quantization.mxfp4.MXFP4Linear`` -- the exact operator the dense MXFP4 RL
    runs, including the detached activation-residual (ResQ) recipe.
    """
    resq = os.environ.get("LUMEN_ATTN_RESQ", "1") != "0"
    try:
        from lumenrl.quantization.mxfp4 import MXFP4Linear

        return "dense", (MXFP4Linear, resq)
    except Exception as exc:
        logger.info("MXFP4 MoE: dense MXFP4Linear unavailable (%s); using PR#39 _MXFP4LinearFn", exc)
        from lumen.modules.mxfp4_attention_linear import (
            _MXFP4LinearFn,
            _WeightPackCache,
            _aiter_ops,
        )

        _aiter_ops()
        return "sonic", (_MXFP4LinearFn, _WeightPackCache)


def _install_te_mxfp4_attention(model: nn.Module, bf16_modules: tuple[str, ...] = ()) -> int:
    """Wrap TE attention linears so their GEMM runs in MXFP4 a4w4.

    TELayerNormColumnParallelLinear fuses an (RMS)LayerNorm before a column-parallel
    GEMM; TERowParallelLinear is a row-parallel GEMM. We reproduce the norm in-Python and
    route the projection through the DENSE Qwen3-8B op ``MXFP4Linear`` (ResQ act-residual +
    FP4 Hadamard backward) when available, else PR#39 ``_MXFP4LinearFn``. TP=1 assumed for
    the row-parallel proj (a TP>1 all-reduce is not added yet).
    """
    import torch

    from lumenrl.quantization.mxfp4_config import MXFP4Config

    selection = MXFP4Config(moe_experts=True, bf16_modules=bf16_modules)
    kind, ops = _resolve_attn_linear_op()

    def _wrap(lin: nn.Module, with_norm: bool) -> bool:
        if lin is None or getattr(lin, "_lumen_te_mxfp4", False):
            return False
        if type(lin).__name__ not in _ATTN_WRAPPABLE:
            return False
        # Only the TE-fused qkv carries the input RMSNorm inside the linear; in the local spec the
        # norm is a separate module that already ran.
        ln_w = getattr(lin, "layer_norm_weight", None) if with_norm else None
        eps = float(getattr(lin, "eps", 1e-5) or 1e-5)
        if kind == "dense":
            MXFP4Linear, resq = ops

            def _proj(inp):
                return MXFP4Linear.apply(inp, lin.weight, resq)
        else:
            _MXFP4LinearFn, _WeightPackCache = ops
            cache = _WeightPackCache(lin, None)
            gaf = bool(getattr(lin, "fuse_wgrad_accumulation", False))

            def _proj(inp):
                return _MXFP4LinearFn.apply(inp, lin.weight, cache.get(lin.weight), gaf)

        def _forward(x, *args, **kwargs):
            inp = x
            if ln_w is not None:
                xf = inp.float()
                inp = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
                       * ln_w.float()).to(x.dtype)
            return _proj(inp), None

        lin.forward = _forward
        lin._lumen_te_mxfp4 = True
        return True

    count = 0
    for layer in _decoder_layers(model):
        attn = getattr(layer, "self_attention", None)
        if attn is None:
            continue
        for name in ('linear_qkv', 'linear_proj'):
            if selection.is_quantized_module(name):
                count += int(_wrap(getattr(attn, name, None), with_norm=name == 'linear_qkv'))
    logger.info("MXFP4 MoE: wrapped %d TE attention linears for a4w4 (op=%s, resq=%s)",
                count, kind, os.environ.get("LUMEN_ATTN_RESQ", "1") != "0")
    return count


def install_mxfp4_moe_pack_cache(model: nn.Module, optimizer=None) -> dict:
    """Install the per-optimizer-step Sonic MXFP4 packed-weight cache lifecycle.

    Idempotent per (model, optimizer). ``optimizer=None`` -> uncached (fresh pack each
    forward), which is correct for a forward-only / reference engine. A later call with a
    real optimizer upgrades the uncached route to generation invalidation.
    """
    from lumen.modules.mxfp4_pack_cache import (
        collect_cache_modules,
        install_mxfp4_pack_cache_lifecycle,
    )

    if not collect_cache_modules(model):
        return {"ok": False, "reason": "no_sonic_expert_cache_modules"}
    return install_mxfp4_pack_cache_lifecycle(model, optimizer)


__all__ = [
    "SONIC_EXPERT_RECIPES",
    "apply_mxfp4_moe_training",
    "install_mxfp4_moe_pack_cache",
]
