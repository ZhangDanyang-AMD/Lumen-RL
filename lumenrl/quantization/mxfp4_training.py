"""Route the actor's decoder-layer linears through native MXFP4 GEMMs.

When ``q/k/v_proj`` (or ``gate/up_proj``) in a layer are all quantized, their
forwards are fused into a single shared-input ``MXFP4Merged3Linear`` /
``MXFP4Merged2Linear`` pass (1 activation ResQ quantize, 1 saved FP4 activation,
1 merged forward/dgrad/wgrad GEMM), matching ATOM's fused rollout projections
while keeping HuggingFace's split parameter names untouched for FSDP2 & sync.
"""

from __future__ import annotations

import logging
import os
from types import MethodType

import torch
import torch.nn as nn

from lumenrl.quantization.mxfp4 import (
    MXFP4Linear,
    MXFP4Merged2Linear,
    MXFP4Merged3Linear,
)
from lumenrl.quantization.mxfp4_config import MXFP4Config

logger = logging.getLogger(__name__)


def _decoder_layers(model: nn.Module) -> nn.ModuleList:
    for name, mod in model.named_modules():
        if name.endswith("layers") and isinstance(mod, nn.ModuleList):
            return mod
    raise ValueError("MXFP4 training: no decoder `layers` ModuleList in the model")


def _mxfp4_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    y = MXFP4Linear.apply(x, self.weight, self._mxfp4_resq, self._mxfp4_cache_slot)
    return y if self.bias is None else y + self.bias


def _bind_merged_qkv(q_mod: nn.Linear, k_mod: nn.Linear, v_mod: nn.Linear) -> None:
    holder = {"x_ptr": None, "k": None, "v": None, "slot": {}}

    def _q_fwd(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        q, k, v = MXFP4Merged3Linear.apply(
            x, q_mod.weight, k_mod.weight, v_mod.weight, self._mxfp4_resq, holder["slot"],
        )
        if q_mod.bias is not None:
            q = q + q_mod.bias
        if k_mod.bias is not None:
            k = k + k_mod.bias
        if v_mod.bias is not None:
            v = v + v_mod.bias
        holder["x_ptr"] = x.data_ptr()
        holder["k"] = k
        holder["v"] = v
        return q

    def _k_fwd(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        if holder["k"] is not None and holder["x_ptr"] == x.data_ptr():
            out = holder["k"]
            holder["k"] = None
            return out
        return _mxfp4_forward(self, x)

    def _v_fwd(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        if holder["v"] is not None and holder["x_ptr"] == x.data_ptr():
            out = holder["v"]
            holder["v"] = None
            holder["x_ptr"] = None
            return out
        return _mxfp4_forward(self, x)

    q_mod.forward = MethodType(_q_fwd, q_mod)
    k_mod.forward = MethodType(_k_fwd, k_mod)
    v_mod.forward = MethodType(_v_fwd, v_mod)


def _bind_merged_gate_up(gate_mod: nn.Linear, up_mod: nn.Linear) -> None:
    holder = {"x_ptr": None, "u": None, "slot": {}}

    def _gate_fwd(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        g, u = MXFP4Merged2Linear.apply(
            x, gate_mod.weight, up_mod.weight, self._mxfp4_resq, holder["slot"],
        )
        if gate_mod.bias is not None:
            g = g + gate_mod.bias
        if up_mod.bias is not None:
            u = u + up_mod.bias
        holder["x_ptr"] = x.data_ptr()
        holder["u"] = u
        return g

    def _up_fwd(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        if holder["u"] is not None and holder["x_ptr"] == x.data_ptr():
            out = holder["u"]
            holder["u"] = None
            holder["x_ptr"] = None
            return out
        return _mxfp4_forward(self, x)

    gate_mod.forward = MethodType(_gate_fwd, gate_mod)
    up_mod.forward = MethodType(_up_fwd, up_mod)


def apply_mxfp4_training(model: nn.Module, cfg: MXFP4Config) -> nn.Module:
    """Patch ``nn.Linear.forward`` in place; parameters and names are unchanged,
    so FSDP sharding, checkpoints and weight sync see a plain BF16 model."""
    if not cfg.training:
        return model
    layers = _decoder_layers(model)
    n = 0
    fused_groups = 0
    for idx, layer in enumerate(layers):
        if not cfg.is_quantized_layer(idx, len(layers)):
            continue
        quantized_in_layer: dict[str, nn.Linear] = {}
        for name, mod in layer.named_modules():
            if isinstance(mod, nn.Linear) and cfg.is_quantized_module(name):
                if mod.in_features % 32 or mod.out_features % 32:
                    raise ValueError(f"MXFP4 needs dims divisible by 32, got {tuple(mod.weight.shape)}")
                mod._mxfp4_resq = cfg.resq == "act"
                mod._mxfp4_cache_slot = {}
                mod.forward = MethodType(_mxfp4_forward, mod)
                leaf = name.rsplit(".", 1)[-1]
                quantized_in_layer[leaf] = mod
                n += 1

        if os.environ.get("LUMENRL_MXFP4_MERGE_PROJS", "0") == "1":
            if all(k in quantized_in_layer for k in ("q_proj", "k_proj", "v_proj")):
                _bind_merged_qkv(
                    quantized_in_layer["q_proj"],
                    quantized_in_layer["k_proj"],
                    quantized_in_layer["v_proj"],
                )
                fused_groups += 1
            if all(k in quantized_in_layer for k in ("gate_proj", "up_proj")):
                _bind_merged_gate_up(
                    quantized_in_layer["gate_proj"],
                    quantized_in_layer["up_proj"],
                )
                fused_groups += 1

    # Optional fused RMSNorm / SwiGLU / RoPE (disabled by default for strict
    # apples-to-apples precision comparisons against unmodified BF16 HF models).
    norm_cnt = mlp_cnt = 0
    rope_patched = False
    if os.environ.get("LUMENRL_FUSED_ACTOR_OPS", "0") == "1":
        from lumenrl.quantization.mxfp4_kernels import (
            FusedRMSNormFn,
            FusedRoPEFn,
            FusedSwiGLUFn,
        )

        def _rmsnorm_forward(self: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
            return FusedRMSNormFn.apply(hidden_states, self.weight, self.variance_epsilon)

        def _swiglu_mlp_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
            g = self.gate_proj(x)
            u = self.up_proj(x)
            return self.down_proj(FusedSwiGLUFn.apply(g, u))

        for mod in model.modules():
            cls_name = type(mod).__name__
            if "RMSNorm" in cls_name and hasattr(mod, "variance_epsilon") and isinstance(getattr(mod, "weight", None), nn.Parameter):
                if mod.weight.dim() == 1 and mod.weight.shape[0] <= 16384:
                    mod.forward = MethodType(_rmsnorm_forward, mod)
                    norm_cnt += 1
            elif cls_name.endswith("MLP") and all(hasattr(mod, a) for a in ("gate_proj", "up_proj", "down_proj", "act_fn")):
                if "SiLU" in type(mod.act_fn).__name__:
                    mod.forward = MethodType(_swiglu_mlp_forward, mod)
                    mlp_cnt += 1

        if os.environ.get("LUMENRL_FUSED_ROPE", "1") != "0":
            import sys
            mod_pkg = sys.modules.get(type(model).__module__)
            orig_rope = getattr(mod_pkg, "apply_rotary_pos_emb", None) if mod_pkg is not None else None
            if orig_rope is not None and not getattr(orig_rope, "_lumenrl_fused_rope", False):
                def _fused_apply_rope(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
                    if unsqueeze_dim == 1 and q.dim() == 4 and k.dim() == 4 and cos.dim() == 3 and (q.shape[-1] % 2 == 0):
                        d = q.shape[-1]
                        half = d // 2
                        if (half & (half - 1)) == 0 and half <= 256:
                            return FusedRoPEFn.apply(q, k, cos, sin)
                    return orig_rope(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)

                _fused_apply_rope._lumenrl_fused_rope = True
                setattr(mod_pkg, "apply_rotary_pos_emb", _fused_apply_rope)
                rope_patched = True

    logger.info(
        "MXFP4 actor: %d linears (%d merged QKV/GateUp, %d fused RMSNorms, %d fused SwiGLUs, fused_rope=%s) in %d/%d layers (resq=%s, bf16 first=%d last=%d, bf16 modules=%s)",
        n, fused_groups, norm_cnt, mlp_cnt, rope_patched, sum(cfg.is_quantized_layer(i, len(layers)) for i in range(len(layers))), len(layers),
        cfg.resq, cfg.num_first_layers_in_bf16, cfg.num_last_layers_in_bf16, list(cfg.bf16_modules),
    )
    return model
