"""ATOM ModelRunner with native MXFP4 decoder linears.

Weights stay BF16 parameters, so ATOM's loader and every weight-sync path
write them unchanged. Each targeted linear keeps a packed FP4 shadow that is
requantized in place after a sync completes (CUDA graphs keep their pointers).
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


def _forward(self, x, x_scale=None, otype=None, out=None):
    if x_scale is not None or out is not None:
        raise ValueError(f"{self.prefix}: MXFP4 linear takes BF16 input without out=")
    y = mxfp4.linear(x, self._mxfp4_w, self._mxfp4_s, self._mxfp4_resq)
    return y if self.bias is None else y + self.bias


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
            w = mod.weight
            if w.dtype != torch.bfloat16 or w.dim() != 2 or getattr(mod, "is_output_padded", False) or getattr(w, "is_shuffled", False):
                raise ValueError(f"{name}: MXFP4 rollout needs an unpadded row-major BF16 weight")
            mod._mxfp4_w, mod._mxfp4_s = (t.contiguous() for t in mxfp4.quantize(w.data))
            mod._mxfp4_resq = cfg.resq == "act"
            mod.forward = MethodType(_forward, mod)
            self._mxfp4_linears.append(mod)
        # Build the per-device decode LUT now: a host->device copy is illegal during graph capture.
        mxfp4.dequantize(self._mxfp4_linears[0]._mxfp4_w[:1], self._mxfp4_linears[0]._mxfp4_s[:1])
        logger.info("%s: MXFP4 rollout on %d linears (resq=%s, %d layers)", self.label, len(self._mxfp4_linears), cfg.resq, num_layers)
        return model

    def _complete_sync(self, require_full, clear_kv_cache=True):
        super()._complete_sync(require_full, clear_kv_cache)
        with torch.no_grad():
            for mod in self._mxfp4_linears:
                p, s = mxfp4.quantize(mod.weight.data)
                mod._mxfp4_w.copy_(p)
                mod._mxfp4_s.copy_(s)
        torch.cuda.synchronize(self.device)
