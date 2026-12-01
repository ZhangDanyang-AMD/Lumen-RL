"""Default-off explicit FSDP2 prefetch depth for the actor's decoder layers.

``RL2_FSDP_PREFETCH=N`` (N >= 1) wraps ``fsdp_backend._apply_fsdp2_sharding``;
after the original wrapping, decoder layer i prefetches layers i+1..i+N in
forward and i-1..i-N in backward through the public FSDPModule API. Sharding
units, dtypes and the math are unchanged.
"""

from __future__ import annotations

import functools
import os
import sys

TARGET = "lumenrl.engine.training.fsdp_backend"


def _layers(model):
    import torch.nn as nn
    from torch.distributed._composable.fsdp import FSDPModule

    for module in model.modules():
        if hasattr(module, "layers") and isinstance(module.layers, nn.ModuleList):
            layers = list(module.layers)
            if layers and all(isinstance(layer, FSDPModule) for layer in layers):
                return layers
    raise RuntimeError("RL2_FSDP_PREFETCH: no FSDP-wrapped decoder layer list found")


def _wrap(module) -> None:
    original = module._apply_fsdp2_sharding
    if getattr(original, "_rl2_prefetch", False):
        return
    depth = int(os.environ["RL2_FSDP_PREFETCH"])
    if depth < 1:
        raise RuntimeError("RL2_FSDP_PREFETCH must be >= 1")

    @functools.wraps(original)
    def apply(model, fsdp_config, *args, **kwargs):
        model = original(model, fsdp_config, *args, **kwargs)
        layers = _layers(model)
        for i, layer in enumerate(layers):
            forward = layers[i + 1:i + 1 + depth]
            backward = [layers[j] for j in range(i - 1, max(-1, i - 1 - depth), -1)]
            if forward:
                layer.set_modules_to_forward_prefetch(forward)
            if backward:
                layer.set_modules_to_backward_prefetch(backward)
        print(f"RL2_FSDP_PREFETCH_INSTALLED pid={os.getpid()} depth={depth} layers={len(layers)} "
              f"reshard_after_forward={fsdp_config.get('reshard_after_forward', True)}",
              file=sys.stderr, flush=True)
        return model

    apply._rl2_prefetch = True
    module._apply_fsdp2_sharding = apply


def install() -> None:
    from importlib.machinery import PathFinder

    if TARGET in sys.modules:
        _wrap(sys.modules[TARGET])
        return

    class _Finder:
        def find_spec(self, fullname, path=None, target=None):
            if fullname != TARGET:
                return None
            spec = PathFinder.find_spec(fullname, path)
            if spec is None or spec.loader is None:
                return spec
            loader = spec.loader

            class _Loader:
                def create_module(self, module_spec):
                    create = getattr(loader, "create_module", None)
                    return create(module_spec) if create is not None else None

                def exec_module(self, module):
                    loader.exec_module(module)
                    _wrap(module)

                def __getattr__(self, name):
                    return getattr(loader, name)

            spec.loader = _Loader()
            return spec

    sys.meta_path.insert(0, _Finder())
