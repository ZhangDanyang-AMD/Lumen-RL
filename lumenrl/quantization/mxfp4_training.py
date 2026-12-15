"""Route the actor's decoder-layer linears through native MXFP4 GEMMs."""

from __future__ import annotations

import logging
from types import MethodType

import torch
import torch.nn as nn

from lumenrl.quantization.mxfp4 import MXFP4Linear
from lumenrl.quantization.mxfp4_config import MXFP4Config

logger = logging.getLogger(__name__)


def _decoder_layers(model: nn.Module) -> nn.ModuleList:
    for name, mod in model.named_modules():
        if name.endswith("layers") and isinstance(mod, nn.ModuleList):
            return mod
    raise ValueError("MXFP4 training: no decoder `layers` ModuleList in the model")


def _mxfp4_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    y = MXFP4Linear.apply(x, self.weight, self._mxfp4_resq)
    return y if self.bias is None else y + self.bias


def apply_mxfp4_training(model: nn.Module, cfg: MXFP4Config) -> nn.Module:
    """Patch ``nn.Linear.forward`` in place; parameters and names are unchanged,
    so FSDP sharding, checkpoints and weight sync see a plain BF16 model."""
    if not cfg.training:
        return model
    layers = _decoder_layers(model)
    n = 0
    for idx, layer in enumerate(layers):
        if not cfg.is_quantized_layer(idx, len(layers)):
            continue
        for name, mod in layer.named_modules():
            if isinstance(mod, nn.Linear) and cfg.is_quantized_module(name):
                if mod.in_features % 32 or mod.out_features % 32:
                    raise ValueError(f"MXFP4 needs dims divisible by 32, got {tuple(mod.weight.shape)}")
                mod._mxfp4_resq = cfg.resq == "act"
                mod.forward = MethodType(_mxfp4_forward, mod)
                n += 1
    logger.info(
        "MXFP4 actor: %d linears in %d/%d layers (resq=%s, bf16 first=%d last=%d, bf16 modules=%s)",
        n, sum(cfg.is_quantized_layer(i, len(layers)) for i in range(len(layers))), len(layers),
        cfg.resq, cfg.num_first_layers_in_bf16, cfg.num_last_layers_in_bf16, list(cfg.bf16_modules),
    )
    return model
