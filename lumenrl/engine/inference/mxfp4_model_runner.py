"""ATOM ModelRunner with native MXFP4 decoder linears.

Keep stable FP4 storage across graph replays. In FP4-only mode, BF16
parameters retain their identity but own storage only during a full reload.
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


@torch.library.custom_op('lumenrl::mxfp4_linear', mutates_args=())
def _mxfp4_linear_op(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, resq: bool) -> torch.Tensor:
    return mxfp4.linear(x, w, s, resq)


@_mxfp4_linear_op.register_fake
def _linear_fake(x, w, s, resq):
    return x.new_empty((*x.shape[:-1], w.shape[0]))


def _forward(self, x, x_scale=None, otype=None, out=None):
    if x_scale is not None or out is not None:
        raise ValueError(f"{self.prefix}: MXFP4 linear takes BF16 input without out=")
    op = torch.ops.lumenrl.mxfp4_linear if torch.compiler.is_compiling() else mxfp4.linear
    y = op(x, self._mxfp4_w, self._mxfp4_s, self._mxfp4_resq)
    return y if self.bias is None else y + self.bias


def _is_moe_router(name: str) -> bool:
    """The MoE router (``...mlp.gate``) is a ReplicatedLinear, i.e. a ``LinearBase``: it must stay bf16.

    Expert selection is a discrete top-k, so FP4 error in the router logits flips experts and shows
    up as train/rollout routing mismatch (MoEResQ, arXiv 2611.04376 keeps routers in BF16).
    """
    return name.endswith((".mlp.gate", ".mlp.gate.weight"))


class MXFP4ModelRunner(RLHFModelRunner):
    def _build_and_load_model(self, config, model_class, device):
        cfg = MXFP4Config.from_json(os.environ[ROLLOUT_ENV])
        if cfg.moe_experts:
            # Before the layers exist: Mxfp4MoEMethod fixes its weight-scale swizzle from the
            # activation quant at construction. Experts become A4W4 (+ResQ), same recipe as training.
            from lumenrl.quantization.mxfp4_moe_resq import install_atom_expert_resq

            install_atom_expert_resq(resq=(cfg.resq == "act"))
        model = super()._build_and_load_model(config, model_class, device)
        if self.world_size != 1:
            raise ValueError("MXFP4 rollout supports TP=1 only")
        names = [n for n, m in model.named_modules() if isinstance(m, LinearBase) and layer_index(n) is not None]
        num_layers = 1 + max(layer_index(n) for n in names)
        self._mxfp4_linears = []
        self._landing = {}
        self._flydsl_experts = {}
        n_router_skipped = 0
        for name, mod in model.named_modules():
            idx = layer_index(name)
            if (cfg.moe_experts and cfg.resq == 'act' and os.getenv('ATOM_USE_TRITON_MOE') == '0'
                    and name.endswith('.mlp.experts') and idx is not None and cfg.is_quantized_layer(idx, num_layers)):
                self._flydsl_experts[name] = mod
            if not isinstance(mod, LinearBase) or idx is None or not cfg.is_quantized_layer(idx, num_layers):
                continue
            if _is_moe_router(name):
                n_router_skipped += 1
                continue
            if not cfg.is_quantized_module(name):
                continue
            w = mod.weight
            if w.dtype != torch.bfloat16 or w.dim() != 2 or getattr(mod, "is_output_padded", False) or getattr(w, "is_shuffled", False):
                raise ValueError(f"{name}: MXFP4 rollout needs an unpadded row-major BF16 weight")
            mod._mxfp4_w, mod._mxfp4_s = (t.contiguous() for t in mxfp4.quantize(w.data))
            mod._mxfp4_resq = cfg.resq == "act"
            mod.forward = MethodType(_forward, mod)
            self._mxfp4_linears.append(mod)
            if cfg.fp4_only:
                self._landing[name + '.weight'] = (w, w.shape)
                w.data = w.new_empty(0)
        logger.info('MXFP4 BF16 keep-outs=%s, released %d landing buffers', cfg.bf16_modules, len(self._landing))
        logger.info(
            "%s: MXFP4 rollout on %d dense linears (resq=%s, %d layers); %d MoE routers kept bf16; "
            "moe_experts=%s",
            self.label, len(self._mxfp4_linears), cfg.resq, num_layers, n_router_skipped, cfg.moe_experts,
        )
        self._capture_ids = None
        if os.environ.get('LUMENRL_ATOM_ROUTE_DIR'):
            from lumenrl.engine.inference.atom_routes import Capture
            self._capture_ids = Capture(model, device, config.max_num_batched_tokens)
        return model

    def run_model(self, input_ids, batch=None):
        from atom.utils.forward_context import get_forward_context
        capture = getattr(self, '_capture_ids', None)
        real = capture is not None and batch is not None and not batch.is_dummy_run
        if real:
            positions = get_forward_context().context.positions
            capture.buf[:, :int(sum(batch.num_scheduled_tokens))].fill_(255)
        output = super().run_model(input_ids, batch)
        if real:
            capture.snapshot(batch, input_ids, positions)
        return output

    def _unreloadable_params(self):
        # Only these four buffers have a BF16 -> packed in-place writer below.
        handled = {
            f"{prefix}.{field}"
            for prefix in getattr(self, "_flydsl_experts", {})
            for field in (
                "w13_weight",
                "w2_weight",
                "w13_weight_scale",
                "w2_weight_scale",
            )
        }
        return [name for name in super()._unreloadable_params() if name not in handled]

    def _apply_fused_expert_weight(self, name, tensor, param_to_module):
        prefix, _, leaf = name.rpartition(".")
        module = self._flydsl_experts.get(prefix)
        if module is None:
            return super()._apply_fused_expert_weight(name, tensor, param_to_module)
        from aiter import QuantType, dtypes
        from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight
        from atom.quantization.quark.utils import quant_weight_online

        gate = leaf == "gate_up_proj"
        shape = (128, 1536, 2048) if gate else (128, 2048, 768)
        if (
            leaf not in ("gate_up_proj", "down_proj")
            or tensor.shape != shape
            or tensor.dtype != torch.bfloat16
        ):
            raise ValueError(
                f"Expected full BF16 expert projection, got {name}: {tensor.shape} {tensor.dtype}"
            )
        field = "w13_weight" if gate else "w2_weight"
        weight, scale = getattr(module, field), getattr(module, field + "_scale")
        q, s = quant_weight_online(
            tensor.to(self.device).reshape(-1, shape[-1]).contiguous(),
            online_quant_type=QuantType.per_1x32,
            online_quant_dtype=dtypes.fp4x2,
        )
        opts = {"is_guinterleave": module.quant_method.is_guinterleave, "gate_up": gate}
        q = moe_shuffle_weight(q.view(*shape[:2], -1), experts_cnt=128, **opts)
        s = moe_shuffle_scale(s.view(-1, shape[-1] // 32), 128, **opts)
        # Keep captured addresses, including the E8M0 scales. Never cast FP4 bytes.
        for dst, src in ((weight, q), (scale, s)):
            if (
                dst.nbytes != src.nbytes
                or dst.element_size() != 1
                or not dst.is_contiguous()
            ):
                raise ValueError(
                    f"Invalid FlyDSL reload layout for {name}: {dst.shape} vs {src.shape}"
                )
        for dst, src in ((weight, q), (scale, s)):
            self._copy_into_param(dst, src.contiguous().view(dst.dtype).view_as(dst))
            self._sync.credit(dst)
        return "updated"

    def _open_sync(self):
        if getattr(self, '_sync', None) is None:
            for param, shape in self._landing.values():
                if not param.numel():
                    param.data = param.new_empty(shape)
        return super()._open_sync()

    def _complete_sync(self, require_full, clear_kv_cache=True):
        if self._landing:
            missing = self._sync.missing({key: val[0] for key, val in self._landing.items()})
            if missing:
                raise RuntimeError(f'FP4-only reload needs every projection: missing {missing[:3]}')
        super()._complete_sync(require_full, clear_kv_cache)
        with torch.no_grad():
            for mod in self._mxfp4_linears:
                p, s = mxfp4.quantize(mod.weight.data)
                mod._mxfp4_w.copy_(p)
                mod._mxfp4_s.copy_(s)
            for param, _ in self._landing.values():
                param.data = param.new_empty(0)
        torch.cuda.synchronize(self.device)
