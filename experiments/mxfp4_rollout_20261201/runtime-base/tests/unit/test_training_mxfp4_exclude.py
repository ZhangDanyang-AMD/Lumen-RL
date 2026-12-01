# SPDX-License-Identifier: MIT
"""Training-side MXFP4 exclusion: matching, defaults, and the refit count.

``online_quant_config.exclude_layer`` keeps layers in BF16 inside ATOM, but
``quantization.training.mxfp4`` used to be a plain bool, so the actor forward
quantized everything eligible no matter what the rollout excluded. The two sides
then score different models; on Qwen3-8B with ``*.down_proj`` excluded on the
rollout side only, that showed up as ``rollout_corr/kl`` ~0.17 and
``mismatch/frac_abs_gt_0.1`` ~45%, spread evenly over response positions.

Stdlib only -- the matcher and the planner deliberately do not import torch. The
assertions live in ``_check_*`` functions taking the implementation under test,
so the same bodies run against the pre-fix behaviour as a negative control (see
``rack65-staging/training-exclude/local_verify.py``).
"""

from __future__ import annotations

import pytest

LAYERS = 36  # Qwen3-8B-Base
ROLLOUT_EXCLUDE = ["lm_head", "*.down_proj"]  # the approved mixed fallback


# --------------------------------------------------------------------------- #
# Assertion bodies
# --------------------------------------------------------------------------- #

def _check_matching_semantics(mod) -> None:
    """Match ATOM's ``_matches_exclude`` with ``check_contains=False``."""
    m = mod.matches_exclude
    # exact and dotted-prefix
    assert m("lm_head", "lm_head")
    assert m("lm_head.weight", "lm_head")
    assert not m("lm_head_extra", "lm_head")
    assert not m("lm_head", "other")
    # glob, including deeper sub-modules
    assert m("model.layers.0.mlp.down_proj", "*.down_proj")
    assert m("model.layers.0.mlp.down_proj.weight", "*.down_proj")
    assert not m("model.layers.0.mlp.up_proj", "*.down_proj")
    assert m("model.layers.7.self_attn.q_proj", "model.layers.?.self_attn.q_proj")
    assert not m("model.layers.17.self_attn.q_proj", "model.layers.?.self_attn.q_proj")
    # regex
    assert m("model.layers.31.mlp.down_proj", r"re:layers\.3[01]\.mlp")
    assert not m("model.layers.29.mlp.down_proj", r"re:layers\.3[01]\.mlp")


def _check_pattern_hits_exactly_37_names(mod) -> None:
    """``lm_head`` + ``*.down_proj`` must select 37 names and nothing else."""
    names = mod.training_projection_names(LAYERS)
    assert len(names) == LAYERS * 7 + 1, len(names)
    hit = [n for n in names if mod.is_excluded(n, ROLLOUT_EXCLUDE)]
    assert len(hit) == 37, (len(hit), hit[:5])
    assert sorted(hit) == sorted(
        [f"model.layers.{i}.mlp.down_proj" for i in range(LAYERS)] + ["lm_head"]
    )
    # Nothing else is touched: every other projection stays quantizable.
    collateral = [
        n for n in names
        if mod.is_excluded(n, ROLLOUT_EXCLUDE)
        and not n.endswith(".down_proj") and n != "lm_head"
    ]
    assert collateral == [], collateral


def _check_exclusions_are_honoured(plan_fn) -> None:
    """The planner must drop ``down_proj`` on every layer and keep the rest."""
    plan = plan_fn(LAYERS, ROLLOUT_EXCLUDE)
    assert plan.excluded_unit_count == LAYERS, (
        f"excluded {plan.excluded_unit_count} units, expected {LAYERS} "
        "(one down_proj per layer); the actor is still quantizing layers the "
        "rollout runs in BF16"
    )
    assert plan.quantized_unit_count == 108, plan.quantized_unit_count
    for layer in plan.layers:
        assert layer.quantized["qkv"] is True
        assert layer.quantized["gate_up"] is True
        assert layer.quantized["o_proj"] is True
        assert layer.quantized["down_proj"] is False, layer.index
    # lm_head is reported as inert: the actor forward never quantized it.
    assert plan.inert_names == ["lm_head"], plan.inert_names
    assert plan.unmatched_patterns == [], plan.unmatched_patterns


def _check_default_is_unchanged(plan_fn, reference) -> None:
    """An empty list must leave every unit quantized, exactly as before."""
    for patterns in (None, [], ()):
        got = plan_fn(LAYERS, patterns)
        want = reference(LAYERS, patterns)
        assert got.excluded_unit_count == 0
        assert got.quantized_unit_count == LAYERS * 4 == 144
        assert got.quantized_unit_count == want.quantized_unit_count
        for a, b in zip(got.layers, want.layers):
            assert a.quantized == b.quantized, (a.index, a.quantized, b.quantized)


def _check_refit_expectation_follows_config(expected_fn) -> None:
    """The guard's count must come from the rollout exclude list."""
    # Nothing excluded: four fused ATOM modules per layer.
    assert expected_fn(LAYERS, []) == 144, f"empty exclude: {expected_fn(LAYERS, [])} != 144"
    # lm_head is not one of the 144, so excluding it changes nothing.
    got = expected_fn(LAYERS, ["lm_head"])
    assert got == 144, f"['lm_head']: {got} != 144"
    # The approved mixed fallback: 144 - 36.
    got = expected_fn(LAYERS, ROLLOUT_EXCLUDE)
    assert got == 108, f"{ROLLOUT_EXCLUDE}: {got} != 108 (the guard must follow the config)"
    # A pattern in HF naming does not reach ATOM's fused qkv_proj.
    got = expected_fn(LAYERS, ["*.q_proj"])
    assert got == 144, f"['*.q_proj'] does not exist on the ATOM side: {got} != 144"
    got = expected_fn(LAYERS, ["*.qkv_proj"])
    assert got == 108, f"['*.qkv_proj']: {got} != 108"
    # Scales with the model.
    got = expected_fn(28, [])
    assert got == 112, f"28 layers, empty exclude: {got} != 112"
    got = expected_fn(28, ROLLOUT_EXCLUDE)
    assert got == 84, f"28 layers, {ROLLOUT_EXCLUDE}: {got} != 84"


def _check_partial_fused_unit_raises(plan_fn, error) -> None:
    """QKV and gate/up are single fused calls; half-excluding them is an error."""
    for patterns in (["*.k_proj"], ["model.layers.3.mlp.up_proj"], [r"re:self_attn\.v_proj"]):
        with pytest.raises(error, match="fused"):
            plan_fn(LAYERS, patterns)
    # Covering the whole unit is fine.
    plan = plan_fn(LAYERS, ["*.q_proj", "*.k_proj", "*.v_proj"])
    assert all(layer.quantized["qkv"] is False for layer in plan.layers)
    assert all(layer.quantized["gate_up"] is True for layer in plan.layers)


def _check_parity_gap_is_reported(mod) -> None:
    """Rollout-only exclusion must be reported as the layers that would diverge."""
    gap = mod.rollout_exclude_not_covered_by_training(LAYERS, ROLLOUT_EXCLUDE, [])
    assert len(gap) == LAYERS, len(gap)
    assert gap[0] == "model.layers.0.mlp.down_proj"
    # Mirrored on both sides there is no gap.
    assert mod.rollout_exclude_not_covered_by_training(
        LAYERS, ROLLOUT_EXCLUDE, ROLLOUT_EXCLUDE) == []
    # lm_head alone never creates a gap: the actor does not quantize it.
    assert mod.rollout_exclude_not_covered_by_training(LAYERS, ["lm_head"], []) == []


# --------------------------------------------------------------------------- #
# pytest entry points
# --------------------------------------------------------------------------- #

def _mod():
    from lumenrl.engine.training import mxfp4_exclude

    return mxfp4_exclude


def test_matching_semantics() -> None:
    _check_matching_semantics(_mod())


def test_pattern_hits_exactly_37_names() -> None:
    _check_pattern_hits_exactly_37_names(_mod())


def test_exclusions_are_honoured() -> None:
    _check_exclusions_are_honoured(_mod().plan_training_exclusions)


def test_default_is_unchanged() -> None:
    from lumenrl.engine.training._legacy_training_mxfp4 import legacy_plan

    _check_default_is_unchanged(_mod().plan_training_exclusions, legacy_plan)


def test_refit_expectation_follows_config() -> None:
    _check_refit_expectation_follows_config(_mod().expected_refit_targets)


def test_partial_fused_unit_raises() -> None:
    mod = _mod()
    _check_partial_fused_unit_raises(mod.plan_training_exclusions, mod.Mxfp4ExcludeError)


def test_parity_gap_is_reported() -> None:
    _check_parity_gap_is_reported(_mod())
