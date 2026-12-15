"""Regression checks for shared Dense/MoE attention projection recipes."""

from types import SimpleNamespace

import pytest
import torch

from lumenrl.quantization import mxfp4
from lumenrl.quantization.mxfp4_config import MXFP4Config
from lumenrl.quantization.mxfp4_moe import _install_te_mxfp4_attention


@pytest.mark.parametrize("keep", ["qkv_proj", "o_proj"])
def test_attention_keep_out(keep, monkeypatch):
    cfg = MXFP4Config.from_config(
        {
            "rollout": {
                "precision": "mxfp4",
                "mxfp4_moe_experts": True,
                "mxfp4_bf16_modules": [keep],
                "mxfp4_fp4_only": True,
            }
        }
    )
    assert cfg == MXFP4Config.from_json(cfg.to_json())
    assert cfg.fp4_only
    assert cfg.is_quantized_module("model.layers.0.self_attn.q_proj") == (
        keep != "qkv_proj"
    )
    assert cfg.is_quantized_module("self_attn.o_proj") == (keep != "o_proj")
    qkv = type("ColumnParallelLinear", (torch.nn.Module,), {})()
    proj = type("RowParallelLinear", (torch.nn.Module,), {})()
    layer = SimpleNamespace(
        self_attention=SimpleNamespace(linear_qkv=qkv, linear_proj=proj)
    )
    model = SimpleNamespace(decoder=SimpleNamespace(layers=[layer]))
    monkeypatch.setenv("LUMEN_ATTN_RESQ", "1")
    assert _install_te_mxfp4_attention(model, cfg.bf16_modules) == 1
    assert hasattr(qkv, "_lumen_te_mxfp4") == (keep != "qkv_proj")
    assert hasattr(proj, "_lumen_te_mxfp4") == (keep != "o_proj")


def test_dense_only_exclusions():
    from lumenrl.core.config import QuantizationConfig

    qcfg = QuantizationConfig()
    qcfg.rollout.precision = "mxfp4"
    qcfg.rollout.mxfp4_moe_experts = True
    qcfg.rollout.mxfp4_fp4_only = True
    assert MXFP4Config.from_config(qcfg).fp4_only
    cfg = MXFP4Config(bf16_modules=("gate_up_proj",))
    assert not cfg.is_quantized_module("mlp.gate_proj")
    assert not cfg.is_quantized_module("mlp.up_proj")
    with pytest.raises(ValueError, match="bf16_modules"):
        MXFP4Config(moe_experts=True, bf16_modules=("gate_up_proj",))
    with pytest.raises(ValueError, match="bf16_modules"):
        MXFP4Config(bf16_modules=("typo",))


def test_dispatch_fallbacks():
    assert not mxfp4._use_dual_a(8, 5120, 2048)
    assert not mxfp4._use_dual_a(6144, 2048, 4096)
    assert not mxfp4._use_dual_a(128, 4096, 4096)
    assert mxfp4._use_dual_a(128, 5120, 2048)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires gfx950")
@pytest.mark.parametrize(
    "m,n,k", [(1, 5120, 2048), (128, 5120, 2048), (6144, 5120, 2048), (128, 2048, 4096)]
)
def test_dual_matches_stacked(m, n, k):
    if "gfx950" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""):
        pytest.skip("requires gfx950")
    torch.manual_seed(42)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wp, ws = mxfp4.quantize(w.detach())
    p, s = mxfp4._operands(x.detach(), True)
    out = mxfp4.gemm(p, s, wp, ws)
    ref = (out[:m].float() + out[m:].float()).bfloat16()
    assert torch.equal(mxfp4.linear(x.detach(), wp, ws, True), ref)
    train = mxfp4.MXFP4Linear.apply(x, w, True)
    assert torch.equal(train, ref)
    train.backward(torch.randn_like(train))
    assert torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all()
