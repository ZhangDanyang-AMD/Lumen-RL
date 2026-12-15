"""MXFP4 rollout/training configuration derived from LumenRL quant settings."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any

RESQ_MODES = ("none", "act")
FUSED_MODULES = ('qkv_proj', 'o_proj', 'gate_up_proj', 'down_proj')
_TO_FUSED = {'q_proj': 'qkv_proj', 'k_proj': 'qkv_proj', 'v_proj': 'qkv_proj',
             'gate_proj': 'gate_up_proj', 'up_proj': 'gate_up_proj',
             'linear_qkv': 'qkv_proj', 'linear_proj': 'o_proj'}
ROLLOUT_ENV = "LUMENRL_ROLLOUT_MXFP4"
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    try:
        return obj.get(key, default)
    except TypeError:
        return getattr(obj, key, default)


@dataclass(frozen=True)
class MXFP4Config:
    rollout: bool = False
    training: bool = False
    resq: str = "none"
    num_first_layers_in_bf16: int = 0
    num_last_layers_in_bf16: int = 0
    moe_experts: bool = False
    bf16_modules: tuple[str, ...] = ()
    fp4_only: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, 'bf16_modules', tuple(self.bf16_modules))
        allowed = FUSED_MODULES[:2] if self.moe_experts else FUSED_MODULES
        if set(self.bf16_modules) - set(allowed):
            raise ValueError(f'mxfp4_bf16_modules takes {allowed}, got {self.bf16_modules}')
        if self.resq not in RESQ_MODES:
            raise ValueError(f"mxfp4_resq must be one of {RESQ_MODES}, got {self.resq!r}")
        if self.training and not self.rollout:
            raise ValueError("quantization.training.mxfp4 requires quantization.rollout.precision=mxfp4")

    @classmethod
    def from_config(cls, quant_config: Any) -> MXFP4Config:
        """Build from ``config.quantization`` (dataclass, DictConfig or dict)."""
        rollout = _get(quant_config, "rollout")
        training = _get(quant_config, "training")

        def keep_out(name: str) -> int:
            v = _get(training, name)
            return int(_get(rollout, name, 0) or 0) if v is None else int(v)

        return cls(
            rollout=str(_get(rollout, "precision", "bf16")).lower().strip() == "mxfp4",
            training=bool(_get(training, "mxfp4", False)),
            resq=str(_get(rollout, "mxfp4_resq", "none") or "none").lower(),
            num_first_layers_in_bf16=keep_out("num_first_layers_in_bf16"),
            num_last_layers_in_bf16=keep_out("num_last_layers_in_bf16"),
            moe_experts=bool(_get(rollout, "mxfp4_moe_experts", False)),
            bf16_modules=tuple(_get(rollout, 'mxfp4_bf16_modules', None) or ()),
            fp4_only=bool(_get(rollout, 'mxfp4_fp4_only', False)),
        )

    def is_quantized_layer(self, idx: int, num_layers: int) -> bool:
        return self.num_first_layers_in_bf16 <= idx < num_layers - self.num_last_layers_in_bf16

    def is_quantized_module(self, name: str) -> bool:
        """Apply ATOM fused projection names to HF and Megatron linears alike."""
        leaf = name.rsplit('.', 1)[-1]
        return _TO_FUSED.get(leaf, leaf) not in self.bf16_modules

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> MXFP4Config:
        return cls(**json.loads(text))


def layer_index(name: str) -> int | None:
    m = _LAYER_RE.search(name)
    return int(m.group(1)) if m else None
