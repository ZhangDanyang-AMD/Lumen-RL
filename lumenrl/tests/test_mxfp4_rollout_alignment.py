"""An MXFP4 actor may only be paired with the rollout quantizer that matches it.

Training quantizes to even (RNE) E8M0 scales; ATOM's generic MXFP4 path rounds
up. On real Qwen3-8B layers the ``mxfp4_2d`` recipe matched the actor byte for
byte while the generic path differed in tens of thousands of scale bytes per
activation, silently. These tests pin the guard that makes that an error.
"""

import pytest

from lumenrl.trainer.rl_trainer import (
    _require_mxfp4_rollout_alignment,
    _training_requests_mxfp4,
)


class _Training:
    def __init__(self, mxfp4):
        self.mxfp4 = mxfp4


class _Quantization:
    def __init__(self, mxfp4):
        self.training = _Training(mxfp4)


class _Config:
    def __init__(self, mxfp4):
        self.quantization = _Quantization(mxfp4)


def test_training_flag_is_read_from_the_actor_quant_config():
    assert _training_requests_mxfp4(_Config(True))
    assert not _training_requests_mxfp4(_Config(False))

    class _None:
        quantization = None

    assert not _training_requests_mxfp4(_None())


def test_mxfp4_actor_accepts_the_matching_recipe():
    _require_mxfp4_rollout_alignment(
        {"global_quant_config": "mxfp4_2d", "exclude_layer": ["lm_head"]}, True
    )


@pytest.mark.parametrize(
    "quant_cfg",
    [None, {}, {"global_quant_config": "mxfp4"}, {"global_quant_config": "per_block_fp8"}],
    ids=["missing", "empty", "generic_mxfp4", "fp8"],
)
def test_mxfp4_actor_refuses_every_other_recipe(quant_cfg):
    with pytest.raises(ValueError, match="mxfp4_2d"):
        _require_mxfp4_rollout_alignment(quant_cfg, True)


def test_non_mxfp4_actor_is_untouched():
    """An FP8 actor keeps its per-block FP8 rollout; the guard is MXFP4-only."""
    _require_mxfp4_rollout_alignment({"global_quant_config": "per_block_fp8"}, False)
    _require_mxfp4_rollout_alignment(None, False)


def test_the_message_names_the_consequence():
    with pytest.raises(ValueError) as excinfo:
        _require_mxfp4_rollout_alignment({"global_quant_config": "mxfp4"}, True)
    message = str(excinfo.value)
    assert "mxfp4_2d" in message
    assert "even" in message
