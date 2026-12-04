"""MXFP4 is explicit, fail-closed, and does not reuse the FP8 storage path."""

import sys
import types

import pytest
import torch
from torch import nn

from lumenrl.engine.training.fsdp_backend import _apply_lumen_fp8


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mxfp4_requests_correct_lumen_recipe(monkeypatch, dtype):
    calls = []

    class Config:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def enable(self, model):
            model.proj._quant_scaling_type = "mxfp4"
            return None, model

    fake = types.ModuleType("lumen.config")
    fake.LumenConfig = Config
    monkeypatch.setitem(sys.modules, "lumen.config", fake)
    for name in ("LUMEN_FP8", "FP8_PARAM_MANAGER", "LUMEN_ROLLOUT"):
        monkeypatch.delenv(name, raising=False)
    model = nn.Module()
    model.proj = nn.Linear(32, 32, dtype=dtype)
    model.norm = nn.LayerNorm(32, dtype=dtype)
    parameters = list(model.parameters())
    assert _apply_lumen_fp8(model, {"mxfp4": True}) is model
    assert all(p.dtype == dtype for p in model.parameters())
    assert all(p is original for p, original in zip(model.parameters(), parameters))
    assert calls == [
        dict(
            format="mxfp4",
            scaling="blockwise",
            block_size=32,
            hf_attn_patch=False,
            lumen_norm=False,
            quantize_output_layer=False,
        )
    ]


@pytest.mark.parametrize(
    "other", [{"fp8": "blockwise2d"}, {"fp8_param_manager": True}, {"rollout": "ATOM"}]
)
def test_mxfp4_rejects_conflicting_recipes(other):
    with pytest.raises(ValueError, match="cannot combine"):
        _apply_lumen_fp8(nn.Module(), {"mxfp4": True, **other})


def test_requested_mxfp4_failure_is_not_swallowed(monkeypatch):
    class Config:
        def __init__(self, **kwargs):
            raise RuntimeError("quantizer unavailable")

    fake = types.ModuleType("lumen.config")
    fake.LumenConfig = Config
    monkeypatch.setitem(sys.modules, "lumen.config", fake)
    for name in ("LUMEN_FP8", "FP8_PARAM_MANAGER", "LUMEN_ROLLOUT"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="quantizer unavailable"):
        _apply_lumen_fp8(nn.Module(), {"mxfp4": True})


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_mxfp4_rejects_unsupported_master_dtype(monkeypatch, dtype):
    for name in ("LUMEN_FP8", "FP8_PARAM_MANAGER", "LUMEN_ROLLOUT"):
        monkeypatch.delenv(name, raising=False)
    model = nn.Module()
    model.proj = nn.Linear(32, 32, dtype=dtype)
    with pytest.raises(ValueError, match="uniform FP32 or BF16"):
        _apply_lumen_fp8(model, {"mxfp4": True})


def test_mxfp4_rejects_mixed_master_dtypes(monkeypatch):
    for name in ("LUMEN_FP8", "FP8_PARAM_MANAGER", "LUMEN_ROLLOUT"):
        monkeypatch.delenv(name, raising=False)
    model = nn.Module()
    model.proj = nn.Linear(32, 32, dtype=torch.float32)
    model.norm = nn.LayerNorm(32, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="uniform FP32 or BF16"):
        _apply_lumen_fp8(model, {"mxfp4": True})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real Lumen GPU quantization")
def test_real_lumen_config_and_actor_wrapper(monkeypatch):
    from lumen.config import LumenConfig

    for name in ("LUMEN_FP8", "FP8_PARAM_MANAGER", "LUMEN_ROLLOUT"):
        monkeypatch.delenv(name, raising=False)
    config = LumenConfig.from_args(types.SimpleNamespace(linear_fp4=True, linear_fp8=False))
    assert config.format == "mxfp4"
    assert config.scaling == "blockwise"
    assert config.quant_config is not None
    model = nn.Module()
    model.proj = nn.Linear(128, 64, bias=False, device="cuda", dtype=torch.bfloat16)
    model.lm_head = nn.Linear(64, 32, bias=False, device="cuda", dtype=torch.bfloat16)
    parameter = model.proj.weight
    model = _apply_lumen_fp8(model, {"mxfp4": True})
    assert model.proj.weight is parameter
    assert model.proj._quant_scaling_type == "mxfp4"
    assert not getattr(model.lm_head, "_quant_enabled", False)
    x = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16)
    output = model.proj(x)
    torch.cuda.synchronize()
    assert output.dtype == torch.bfloat16
    assert torch.isfinite(output).all()
