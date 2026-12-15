"""ATOM ModelRunner with native MXFP4 decoder linears.

The forward reads a packed FP4 weight (`_mxfp4_w`/`_mxfp4_s`), never the BF16
parameter, so the BF16 `weight` is dead storage between weight syncs. We keep
it exactly as long as overlay keeps its float32 staging buffer -- freed at
steady state, materialised only while a sync is writing into it:

  load         quantize BF16 -> FP4 shadow, then free `weight.data`
  sync begin   (`_open_sync`) restore a BF16 `weight` buffer for ATOM to fill
  sync end     (`_complete_sync`) requantize `weight` -> FP4 shadow, free again

So steady-state rollout holds FP4 only (matching overlay's in-place online
quant), and `gpu_memory_utilization` gets the same KV budget as the BF16 run.
The FP4 shadow is a stable allocation we only ever ``copy_`` into, so captured
CUDA graphs keep their pointers across a sync.
"""

from __future__ import annotations

import logging
import os
from types import MethodType

import torch
from atom.model_ops.linear import LinearBase
from atom.rollout.model_runner_ext import RLHFModelRunner

from lumenrl.quantization import mxfp4
from lumenrl.quantization.mxfp4_config import ROLLOUT_ENV, MXFP4Config, layer_index

logger = logging.getLogger("atom")

_EMPTY = 0  # placeholder numel for a freed BF16 weight buffer


@torch.library.custom_op("lumenrl::mxfp4_linear", mutates_args=())
def _mxfp4_linear_op(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, resq: bool) -> torch.Tensor:
    return mxfp4.linear(x, w, s, resq)


@_mxfp4_linear_op.register_fake
def _(x, w, s, resq):
    return x.new_empty((*x.shape[:-1], w.shape[0]))


def _forward(self, x, x_scale=None, otype=None, out=None):
    if x_scale is not None or out is not None:
        raise ValueError(f"{self.prefix}: MXFP4 linear takes BF16 input without out=")
    # An opaque custom op: ATOM's compilation level 3 traces the model into one
    # dynamo graph, and the Triton/AITER Python wrappers inside mxfp4.linear
    # would otherwise break it into several ("VllmBackend can only be called once").
    y = torch.ops.lumenrl.mxfp4_linear(x, self._mxfp4_w, self._mxfp4_s, self._mxfp4_resq)
    return y if self.bias is None else y + self.bias


def _free_weight(mod: torch.nn.Module) -> None:
    """Drop the BF16 weight storage, keeping the Parameter object (so ATOM's
    cached name->param mapping and every attribute on it stay valid)."""
    mod.weight.data = torch.empty(_EMPTY, dtype=torch.bfloat16, device=mod._mxfp4_w.device)


def _restore_weight(mod: torch.nn.Module) -> None:
    """Re-materialise the full BF16 landing buffer ATOM's loader writes into."""
    if mod.weight.data.numel() != mod._mxfp4_numel:
        mod.weight.data = torch.empty(
            mod._mxfp4_wshape, dtype=torch.bfloat16, device=mod._mxfp4_w.device
        )


class MXFP4ModelRunner(RLHFModelRunner):
    def _build_and_load_model(self, config, model_class, device):
        model = super()._build_and_load_model(config, model_class, device)
        cfg = MXFP4Config.from_json(os.environ[ROLLOUT_ENV])
        if self.world_size != 1:
            raise ValueError("MXFP4 rollout supports TP=1 only")
        names = [n for n, m in model.named_modules() if isinstance(m, LinearBase) and layer_index(n) is not None]
        num_layers = 1 + max(layer_index(n) for n in names)
        self._mxfp4_linears = []
        for name, mod in model.named_modules():
            idx = layer_index(name)
            if not isinstance(mod, LinearBase) or idx is None or not cfg.is_quantized_layer(idx, num_layers):
                continue
            if not cfg.is_quantized_module(name):
                continue  # BF16 keep-out (quantization.rollout.mxfp4_bf16_modules)
            w = mod.weight
            if w.dtype != torch.bfloat16 or w.dim() != 2 or getattr(mod, "is_output_padded", False) or getattr(w, "is_shuffled", False):
                raise ValueError(f"{name}: MXFP4 rollout needs an unpadded row-major BF16 weight")
            mod._mxfp4_w, mod._mxfp4_s = (t.contiguous() for t in mxfp4.quantize(w.data))
            mod._mxfp4_resq = cfg.resq == "act"
            mod._mxfp4_wshape = tuple(w.shape)
            mod._mxfp4_numel = w.numel()
            mod.forward = MethodType(_forward, mod)
            _free_weight(mod)  # FP4 shadow is the live weight now; BF16 is dead storage
            self._mxfp4_linears.append(mod)
        logger.info(
            "%s: MXFP4 rollout on %d linears (resq=%s, %d layers, bf16 modules=%s), BF16 weights freed to FP4-only",
            self.label, len(self._mxfp4_linears), cfg.resq, num_layers, list(cfg.bf16_modules),
        )
        return model

    def _open_sync(self):
        # First bucket of a sync: give ATOM's loader a BF16 buffer to fill.
        if getattr(self, "_sync", None) is None:
            for mod in self._mxfp4_linears:
                _restore_weight(mod)
        return super()._open_sync()

    def _complete_sync(self, require_full, clear_kv_cache=True):
        super()._complete_sync(require_full, clear_kv_cache)
        with torch.no_grad():
            for mod in self._mxfp4_linears:
                p, s = mxfp4.quantize(mod.weight.data)
                mod._mxfp4_w.copy_(p)
                mod._mxfp4_s.copy_(s)
                _free_weight(mod)  # back to FP4-only steady state
        torch.cuda.synchronize(self.device)
