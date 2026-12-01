# SPDX-License-Identifier: MIT
"""Per-layer MXFP4 exclusion for the training side, matching ATOM's semantics.

The rollout side already has this: ``atom_cfg.online_quant_config.exclude_layer``
is a list of patterns that ATOM resolves with ``QuantizationConfig._matches_exclude``.
``quantization.training.mxfp4`` was a plain bool, so the actor forward quantized
every eligible linear no matter what the rollout excluded. Excluding layers on one
side only means the two sides run different models, which shows up as a large
``rollout_corr/kl`` spread evenly over response positions rather than as a few bad
tokens.

This module is deliberately dependency-free (``re`` and ``fnmatch` only): the
refit guard in the trainer, the alignment installer and the tests all need the
same matcher, and none of them should drag torch or a config loader in to get it.

Two name spaces matter and they are not the same:

* **ATOM / rollout units** -- ATOM fuses the projections, so its module names are
  ``...self_attn.qkv_proj``, ``...self_attn.o_proj``, ``...mlp.gate_up_proj``,
  ``...mlp.down_proj``: four per decoder layer. A 36-layer Qwen3-8B therefore has
  144 online-quantized targets, which is where the refit guard's 144 came from.
  A pattern like ``*.q_proj`` matches nothing on this side.
* **Training projections** -- the actor model is HF, so the modules are
  ``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``, ``gate_proj``, ``up_proj``,
  ``down_proj`` per layer, plus ``lm_head``.

``quantization.training.mxfp4_exclude_layers`` is matched against the **training
projection** names, so the patterns a user already writes for the rollout
(``lm_head``, ``*.down_proj``) select the same weights on both sides. Where the
training forward fuses a unit (QKV, gate/up) the unit can only be excluded as a
whole, so a pattern that covers some but not all of its projections is an error
rather than a silent half-measure.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field

# Per decoder layer, the units the training forward can quantize, and the HF
# projection names each one is built from. Order is the install order.
TRAINING_UNITS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("qkv", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")),
    ("gate_up", ("mlp.gate_proj", "mlp.up_proj")),
    ("o_proj", ("self_attn.o_proj",)),
    ("down_proj", ("mlp.down_proj",)),
)

# Per decoder layer, the module names ATOM online-quantizes (fused).
ATOM_UNIT_SUFFIXES: tuple[str, ...] = (
    "self_attn.qkv_proj",
    "self_attn.o_proj",
    "mlp.gate_up_proj",
    "mlp.down_proj",
)

# The training forward leaves this one in BF16 regardless (see
# atom_op_alignment.install_atom_op_alignment: lm_head is installed with
# quantized=False), so excluding it on the training side is a no-op.
NEVER_QUANTIZED_ON_TRAINING_SIDE: tuple[str, ...] = ("lm_head",)


class Mxfp4ExcludeError(ValueError):
    """A pattern selects part of a fused unit, or is otherwise unusable."""


def matches_exclude(layer_name: str, pattern: str) -> bool:
    """Does ``pattern`` exclude ``layer_name``?

    Byte-compatible with ATOM ``QuantizationConfig._matches_exclude`` called with
    ``check_contains=False`` (its default):

    * ``re:`` prefix -> ``re.search`` of the remainder;
    * a pattern containing ``*`` or ``?`` -> ``fnmatch``, also matching deeper
      sub-modules via ``pattern + ".*"``;
    * otherwise exact match, or prefix match on a dotted boundary, so that
      ``lm_head`` also excludes ``lm_head.weight``.
    """
    if pattern.startswith("re:"):
        return re.search(pattern[3:], layer_name) is not None
    if "*" in pattern or "?" in pattern:
        return (fnmatch.fnmatch(layer_name, pattern)
                or fnmatch.fnmatch(layer_name, pattern + ".*"))
    return layer_name == pattern or layer_name.startswith(pattern + ".")


def is_excluded(layer_name: str, patterns: list[str] | tuple[str, ...] | None) -> bool:
    return any(matches_exclude(layer_name, p) for p in (patterns or ()))


def training_projection_names(num_layers: int) -> list[str]:
    """Every HF linear the actor forward could quantize, plus ``lm_head``."""
    names = []
    for index in range(num_layers):
        for _unit, projections in TRAINING_UNITS:
            names.extend(f"model.layers.{index}.{p}" for p in projections)
    names.extend(NEVER_QUANTIZED_ON_TRAINING_SIDE)
    return names


def atom_unit_names(num_layers: int) -> list[str]:
    """Every module ATOM online-quantizes, in ATOM's fused naming."""
    return [f"model.layers.{index}.{suffix}"
            for index in range(num_layers)
            for suffix in ATOM_UNIT_SUFFIXES]


@dataclass
class LayerPlan:
    """Which units of one decoder layer stay quantized."""

    index: int
    quantized: dict[str, bool] = field(default_factory=dict)

    @property
    def excluded_units(self) -> list[str]:
        return [name for name, keep in self.quantized.items() if not keep]


@dataclass
class TrainingExcludePlan:
    num_layers: int
    patterns: tuple[str, ...]
    layers: list[LayerPlan]
    matched_names: list[str]
    unmatched_patterns: list[str]
    inert_names: list[str]

    @property
    def excluded_unit_count(self) -> int:
        return sum(len(layer.excluded_units) for layer in self.layers)

    @property
    def quantized_unit_count(self) -> int:
        return self.num_layers * len(TRAINING_UNITS) - self.excluded_unit_count

    def summary(self) -> str:
        per_unit: dict[str, int] = {}
        for layer in self.layers:
            for unit in layer.excluded_units:
                per_unit[unit] = per_unit.get(unit, 0) + 1
        excluded = ", ".join(f"{k}x{v}" for k, v in sorted(per_unit.items())) or "none"
        return (
            f"layers={self.num_layers} patterns={list(self.patterns)} "
            f"matched_names={len(self.matched_names)} excluded_units={excluded} "
            f"quantized_units={self.quantized_unit_count} inert={self.inert_names} "
            f"unmatched_patterns={self.unmatched_patterns}"
        )


def plan_training_exclusions(
    num_layers: int,
    patterns: list[str] | tuple[str, ...] | None,
) -> TrainingExcludePlan:
    """Resolve ``patterns`` into per-layer, per-unit decisions.

    Raises ``Mxfp4ExcludeError`` when a pattern covers part of a fused unit: the
    training forward computes QKV and gate/up in one call each, so there is no
    way to honour "exclude only k_proj", and quietly excluding or quietly keeping
    the whole unit would both be wrong.
    """
    if num_layers <= 0:
        raise Mxfp4ExcludeError(f"num_layers must be positive, got {num_layers}")
    patterns = tuple(patterns or ())
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip():
            raise Mxfp4ExcludeError(f"exclude patterns must be non-empty strings, got {pattern!r}")

    matched: list[str] = []
    used: set[str] = set()
    layers: list[LayerPlan] = []
    for index in range(num_layers):
        plan = LayerPlan(index=index)
        for unit, projections in TRAINING_UNITS:
            hits = []
            for projection in projections:
                name = f"model.layers.{index}.{projection}"
                hitting = [p for p in patterns if matches_exclude(name, p)]
                if hitting:
                    hits.append(name)
                    matched.append(name)
                    used.update(hitting)
            if hits and len(hits) != len(projections):
                raise Mxfp4ExcludeError(
                    f"layer {index} unit {unit!r} is computed as one fused call over "
                    f"{list(projections)}, but the exclude patterns {list(patterns)} "
                    f"select only {hits}. Exclude the whole unit or none of it."
                )
            plan.quantized[unit] = not hits
        layers.append(plan)

    inert = []
    for name in NEVER_QUANTIZED_ON_TRAINING_SIDE:
        hitting = [p for p in patterns if matches_exclude(name, p)]
        if hitting:
            matched.append(name)
            used.update(hitting)
            inert.append(name)

    return TrainingExcludePlan(
        num_layers=num_layers,
        patterns=patterns,
        layers=layers,
        matched_names=matched,
        unmatched_patterns=[p for p in patterns if p not in used],
        inert_names=inert,
    )


def expected_refit_targets(
    num_layers: int,
    rollout_exclude: list[str] | tuple[str, ...] | None,
) -> int:
    """How many MXFP4 refit targets ATOM should report for this rollout config.

    Replaces the hard-coded 144: that was ``36 layers x 4 fused units`` with
    ``lm_head`` already excluded. Excluding ``*.down_proj`` as well leaves 108.
    """
    if num_layers <= 0:
        raise Mxfp4ExcludeError(f"num_layers must be positive, got {num_layers}")
    return sum(1 for name in atom_unit_names(num_layers)
               if not is_excluded(name, rollout_exclude))


def rollout_exclude_not_covered_by_training(
    num_layers: int,
    rollout_exclude: list[str] | tuple[str, ...] | None,
    training_exclude: list[str] | tuple[str, ...] | None,
) -> list[str]:
    """ATOM units the rollout drops but the training side would still quantize.

    Any name in this list is a layer where the two sides run different numerics,
    which is the failure the training exclude list exists to prevent. ``lm_head``
    never appears: the training forward does not quantize it in the first place.
    """
    plan = plan_training_exclusions(num_layers, training_exclude)
    still_quantized = {
        f"model.layers.{layer.index}.{suffix}"
        for layer in plan.layers
        for unit, suffix in (
            ("qkv", "self_attn.qkv_proj"),
            ("gate_up", "mlp.gate_up_proj"),
            ("o_proj", "self_attn.o_proj"),
            ("down_proj", "mlp.down_proj"),
        )
        if layer.quantized.get(unit, False)
    }
    return sorted(
        name for name in atom_unit_names(num_layers)
        if is_excluded(name, rollout_exclude) and name in still_quantized
    )
