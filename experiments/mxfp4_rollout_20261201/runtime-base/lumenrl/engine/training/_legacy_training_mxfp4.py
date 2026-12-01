# SPDX-License-Identifier: MIT
"""Pre-fix training-side MXFP4 behaviour, transcribed for comparison.

Before ``mxfp4_exclude_layers`` existed, ``install_atom_op_alignment`` took a
single ``mxfp4: bool`` and installed all four fused units of every decoder layer
with ``quantized=mxfp4`` (Lumen-RL ``9cc021f``,
``lumenrl/engine/training/atom_op_alignment.py`` lines 435-454), and the refit
guard compared the replica receipts against a literal ``144``
(``lumenrl/trainer/rl_trainer.py`` line 1152).

This module models exactly that. It exists to be:

* the reference proving the default (empty exclude list) is unchanged;
* the negative control, so the suite can be run against the old behaviour and
  seen to fail. A test that cannot fail proves nothing.

Nothing in the product imports this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field

LEGACY_REFIT_TARGETS = 144
LEGACY_UNITS = ("qkv", "gate_up", "o_proj", "down_proj")


@dataclass
class LegacyLayerPlan:
    index: int
    quantized: dict[str, bool] = field(default_factory=dict)

    @property
    def excluded_units(self) -> list[str]:
        return [name for name, keep in self.quantized.items() if not keep]


@dataclass
class LegacyPlan:
    num_layers: int
    layers: list[LegacyLayerPlan]
    inert_names: list[str] = field(default_factory=list)
    unmatched_patterns: list[str] = field(default_factory=list)
    matched_names: list[str] = field(default_factory=list)

    @property
    def excluded_unit_count(self) -> int:
        return sum(len(layer.excluded_units) for layer in self.layers)

    @property
    def quantized_unit_count(self) -> int:
        return self.num_layers * len(LEGACY_UNITS) - self.excluded_unit_count


def legacy_plan(num_layers: int, patterns=None) -> LegacyPlan:
    """Every unit quantized, whatever the patterns say -- the old behaviour."""
    return LegacyPlan(
        num_layers=num_layers,
        layers=[
            LegacyLayerPlan(index=i, quantized={unit: True for unit in LEGACY_UNITS})
            for i in range(num_layers)
        ],
    )


def legacy_expected_refit_targets(num_layers: int, rollout_exclude=None) -> int:
    """The hard-coded guard: 144 regardless of model size or exclude list."""
    return LEGACY_REFIT_TARGETS
