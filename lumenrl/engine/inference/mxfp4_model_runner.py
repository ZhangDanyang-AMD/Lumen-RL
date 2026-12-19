"""ATOM ModelRunner with native MXFP4 decoder linears.

The forward reads a packed FP4 weight (`_mxfp4_w`/`_mxfp4_s`), never the BF16
parameter, so the BF16 `weight` is dead storage between weight syncs:

  load         quantize + preshuffle BF16 -> FP4 shadow, free `weight.data`,
               empty allocator & reset peak stats so KV budget gets the freed ~7.8 GB
  sync begin   (`_open_sync`) restore a BF16 `weight` buffer for ATOM to fill
  sync end     (`_complete_sync`) requantize + preshuffle `weight` -> FP4 shadow,
               free `weight.data` & return cached blocks

The FP4 shadow is a stable uint8 allocation we only ever ``copy_`` into, so
captured CUDA graphs keep their pointers across a sync.
"""

from __future__ import annotations

import gc
import logging
import os
from types import MethodType

import torch
from atom.model_ops.linear import LinearBase
from atom.rollout.model_runner_ext import RLHFModelRunner

from lumenrl.engine.inference.suffix_drafter import install_suffix_drafter
from lumenrl.quantization import mxfp4
from lumenrl.quantization.mxfp4_config import ROLLOUT_ENV, MXFP4Config, layer_index

install_suffix_drafter()

logger = logging.getLogger("atom")

_EMPTY = 0  # placeholder numel for a freed BF16 weight buffer


@torch.library.custom_op("lumenrl::mxfp4_linear", mutates_args=())
def _mxfp4_linear_op(
    x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, resq: bool, preshuffled: bool = True,
) -> torch.Tensor:
    if preshuffled:
        from aiter import dtypes

        return mxfp4.linear_preshuffled(x, w.view(dtypes.fp4x2), s.view(dtypes.fp8_e8m0), resq)
    return mxfp4.linear(x, w, s, resq)


@_mxfp4_linear_op.register_fake
def _(x, w, s, resq, preshuffled=True):
    return x.new_empty((*x.shape[:-1], w.shape[0]))


def _forward(self, x, x_scale=None, otype=None, out=None):
    if x_scale is not None or out is not None:
        raise ValueError(f"{self.prefix}: MXFP4 linear takes BF16 input without out=")
    y = torch.ops.lumenrl.mxfp4_linear(
        x, self._mxfp4_w, self._mxfp4_s, self._mxfp4_resq, self._mxfp4_preshuf,
    )
    if self.bias is not None:
        y = y + self.bias
    if getattr(self, "tp_dim", None) == 1 and getattr(self, "tp_size", 1) > 1 and getattr(self, "reduce_results", True):
        from atom.model_ops.communication_op import tensor_model_parallel_all_reduce

        y = tensor_model_parallel_all_reduce(y)
    return y


def _free_weight(mod: torch.nn.Module) -> None:
    """Drop the BF16 weight storage, keeping the Parameter object."""
    mod.weight.data = torch.empty(_EMPTY, dtype=torch.bfloat16, device=mod._mxfp4_w.device)


def _restore_weight(mod: torch.nn.Module) -> None:
    """Re-materialise the full BF16 landing buffer ATOM's loader writes into."""
    if mod.weight.data.numel() != mod._mxfp4_numel:
        mod.weight.data = torch.empty(
            mod._mxfp4_wshape, dtype=torch.bfloat16, device=mod._mxfp4_w.device
        )


def _encode_weight(w_bf16: torch.Tensor, preshuf: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if preshuf:
        w_asm, ws_asm = mxfp4.quantize_weight_preshuffled(w_bf16)
        return w_asm.view(torch.uint8).contiguous(), ws_asm.view(torch.uint8).contiguous()
    p, s = mxfp4.quantize(w_bf16)
    return p.contiguous(), s.contiguous()


class MXFP4ModelRunner(RLHFModelRunner):
    def _setup_device_and_distributed(self, rank, config):
        # ROCm 7.2.4 requires hipDeviceMallocUncached sizes to be 2 MiB-aligned
        # for hipIpcGetMemHandle; align CustomAllreduce._meta_size so hardware
        # Lamport custom all-reduce & all-gather work at full speed on gfx950.
        try:
            from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
            if not getattr(CustomAllreduce, "_lumenrl_aligned_meta", False):
                _orig_meta = CustomAllreduce._meta_size
                _GRAIN = 2 * 1024 * 1024
                CustomAllreduce._meta_size = (
                    lambda self_ca: ((_orig_meta(self_ca) + _GRAIN - 1) // _GRAIN) * _GRAIN
                )
                CustomAllreduce._lumenrl_aligned_meta = True
        except Exception:
            pass
        if os.environ.get("LUMENRL_DISABLE_CUSTOM_AR", "0") in ("1", "true", "True"):
            config.disable_custom_all_reduce = True
        super()._setup_device_and_distributed(rank, config)

    def _build_and_load_model(self, config, model_class, device):
        model = super()._build_and_load_model(config, model_class, device)
        cfg = MXFP4Config.from_json(os.environ[ROLLOUT_ENV])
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
            n_out, k_in = w.shape
            preshuf = mxfp4.can_preshuffle(n_out, k_in)
            mod._mxfp4_preshuf = preshuf
            mod._mxfp4_w, mod._mxfp4_s = _encode_weight(w.data, preshuf)
            mod._mxfp4_resq = cfg.resq == "act"
            mod._mxfp4_wshape = tuple(w.shape)
            mod._mxfp4_numel = w.numel()
            mod.forward = MethodType(_forward, mod)
            _free_weight(mod)  # FP4 shadow is the live weight now; BF16 is dead storage
            self._mxfp4_linears.append(mod)

        # Return freed BF16 weight blocks to the driver and reset PyTorch's peak
        # watermark so ATOM's KV budget reflects the true ~7.9 GB FP4 footprint
        # instead of the transient ~15.7 GB BF16 load peak.
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        logger.info(
            "%s: MXFP4 rollout on %d linears (resq=%s, %d layers, bf16 modules=%s, preshuffled=True), BF16 weights freed (alloc=%.2fGB)",
            self.label, len(self._mxfp4_linears), cfg.resq, num_layers, list(cfg.bf16_modules),
            torch.cuda.memory_allocated(device) / (1024 ** 3),
        )
        return model

    def _open_sync(self):
        # First bucket of a sync: give ATOM's loader a BF16 buffer to fill.
        if getattr(self, "_sync", None) is None:
            for mod in self._mxfp4_linears:
                _restore_weight(mod)
        return super()._open_sync()

    def _close_shm_cache(self) -> None:
        cache = getattr(self, "_shm_cache", None)
        if cache is None:
            return
        self._shm_cache = None
        _name, shm, buf_t, pinned_ptr = cache
        from lumenrl.engine.inference.bucketed_weight_transfer import hip_unpin_host_ptr

        hip_unpin_host_ptr(pinned_ptr)
        del buf_t
        try:
            shm.close()
        except Exception:
            pass

    def _discard_failed_weight_sync(self):
        self._close_shm_cache()
        return super()._discard_failed_weight_sync()

    def update_weights_from_shm(
        self,
        shm_name: str,
        bucket_meta: dict,
        is_last: bool = True,
        require_full: bool = False,
    ) -> int:
        from multiprocessing import shared_memory as _shm_mod
        from unittest.mock import patch

        from atom.rollout.weight_bucket import bucket_entries, decode_bucket
        from atom.rollout.weight_updater import _refused_if_it_raises

        from lumenrl.engine.inference.bucketed_weight_transfer import hip_pin_host_tensor

        self._module_readers_awaited = False
        try:
            cache = getattr(self, "_shm_cache", None)
            if cache is not None and cache[0] != shm_name:
                self._close_shm_cache()
                cache = None
            if cache is None:
                with (
                    _refused_if_it_raises(self.label),
                    patch(
                        "multiprocessing.resource_tracker.register",
                        lambda *args, **kwargs: None,
                    ),
                ):
                    shm = _shm_mod.SharedMemory(name=shm_name)
                buf_t = torch.frombuffer(shm.buf, dtype=torch.uint8)
                pinned_ptr = hip_pin_host_tensor(buf_t)
                cache = (shm_name, shm, buf_t, pinned_ptr)
                self._shm_cache = cache

            with _refused_if_it_raises(self.label):
                views = decode_bucket(bucket_entries(bucket_meta), cache[2])
            return self._write_batch(
                "SHM", views, complete=is_last, require_full=require_full
            )
        except Exception:
            self._discard_failed_weight_sync()
            raise
        finally:
            if is_last:
                self._close_shm_cache()

    def _complete_sync(self, require_full, clear_kv_cache=True):
        self._close_shm_cache()
        super()._complete_sync(require_full, clear_kv_cache)
        with torch.no_grad():
            for mod in self._mxfp4_linears:
                p, s = _encode_weight(mod.weight.data, mod._mxfp4_preshuf)
                mod._mxfp4_w.copy_(p)
                mod._mxfp4_s.copy_(s)
                del p, s
                _free_weight(mod)  # back to FP4-only steady state
        torch.cuda.empty_cache()
        torch.cuda.synchronize(self.device)
