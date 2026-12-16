from __future__ import annotations

import importlib.util

import pytest
import torch

from lumenrl.core.config import QuantizationConfig
from lumenrl.quantization.mxfp4_config import MXFP4Config, layer_index

_HAS_AITER = importlib.util.find_spec("aiter") is not None
gpu = pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_AITER), reason="needs a GPU with AITER")


def _rrmse(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm())


def test_config_defaults_off() -> None:
    cfg = MXFP4Config.from_config(QuantizationConfig())
    assert not cfg.rollout and not cfg.training and cfg.resq == "none"


def test_config_training_follows_rollout_keep_outs() -> None:
    q = QuantizationConfig()
    q.rollout.precision = "mxfp4"
    q.rollout.mxfp4_resq = "act"
    q.rollout.num_last_layers_in_bf16 = 4
    q.training.mxfp4 = True
    cfg = MXFP4Config.from_config(q)
    assert cfg.rollout and cfg.training and cfg.resq == "act"
    assert [i for i in range(36) if not cfg.is_quantized_layer(i, 36)] == [32, 33, 34, 35]
    assert MXFP4Config.from_json(cfg.to_json()) == cfg


def test_config_rejects_training_without_rollout() -> None:
    q = QuantizationConfig()
    q.training.mxfp4 = True
    with pytest.raises(ValueError):
        MXFP4Config.from_config(q)


def test_config_from_dict() -> None:
    cfg = MXFP4Config.from_config({"rollout": {"precision": "MXFP4"}, "training": {"mxfp4": True}})
    assert cfg.rollout and cfg.training


def test_layer_index() -> None:
    assert layer_index("model.layers.31.mlp.down_proj") == 31
    assert layer_index("lm_head") is None


@gpu
def test_resq_single_gemm_matches_two_passes() -> None:
    from lumenrl.quantization import mxfp4

    torch.manual_seed(0)
    x = torch.randn(77, 1024, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(512, 1024, device="cuda", dtype=torch.bfloat16) * 0.02
    wp, ws = mxfp4.quantize(w)
    xp, xs = mxfp4.quantize(x)
    main = mxfp4.gemm(xp, xs, wp, ws)
    dp, ds = mxfp4.quantize(x - mxfp4.dequantize(xp, xs))
    two = (main.float() + mxfp4.gemm(dp, ds, wp, ws).float()).to(torch.bfloat16)
    assert _rrmse(mxfp4.linear(x, wp, ws, resq=True), two) < 1e-3
    assert torch.equal(mxfp4.linear(x, wp, ws, resq=False), main)
    ref = x @ w.t()
    assert _rrmse(two, ref) < _rrmse(main, ref)


@gpu
@pytest.mark.parametrize("m", [1, 77, 256])
def test_resq_gemm_reuses_packed_weight_storage(monkeypatch, m: int) -> None:
    """ResQ must pass a weight view to the kernel without changing its result."""
    from lumenrl.quantization import mxfp4
    from lumenrl.quantization import mxfp4_kernels as kernels

    torch.manual_seed(0)
    x = torch.randn(m, 1024, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(512, 1024, device="cuda", dtype=torch.bfloat16) * 0.02
    wp, ws = mxfp4.quantize(w)
    p, s = kernels.resq_quantize(x)
    expected = mxfp4._gemm_operands(p, s, wp, ws, m, x.dtype)
    kernel = kernels._resq_gemm_kernel
    calls = []

    class CheckedLauncher:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def checked(*args, **kwargs):
                weight_view = args[2]
                assert weight_view.data_ptr() == wp.data_ptr()
                assert weight_view.shape == wp.T.shape
                assert weight_view.stride() == wp.T.stride()
                calls.append(True)
                return launch(*args, **kwargs)

            return checked

    monkeypatch.setattr(kernels, "_resq_gemm_kernel", CheckedLauncher())
    actual = kernels.resq_gemm(p[:m], p[m:], wp, s[:m], s[m:], ws)
    torch.cuda.synchronize()
    assert calls == [True]
    assert _rrmse(actual, expected) < 1e-3


@gpu
@pytest.mark.parametrize("m,k", [(1, 4096), (77, 1024), (300, 12288)])
def test_resq_kernel_matches_unfused(m: int, k: int) -> None:
    from lumenrl.quantization import mxfp4
    from lumenrl.quantization.mxfp4_kernels import resq_quantize

    torch.manual_seed(0)
    x = torch.randn(m, k + 64, device="cuda", dtype=torch.bfloat16)[:, :k] * 3
    x[:, ::97] *= 50
    xp, xs = mxfp4.quantize(x)
    dp, ds = mxfp4.quantize(x - mxfp4.dequantize(xp, xs))
    p, s = resq_quantize(x)
    assert torch.equal(p, torch.cat((xp, dp)))
    assert torch.equal(s, torch.cat((xs, ds))[:, : k // 32])


@gpu
def test_linear_function_gradients_track_bf16() -> None:
    from lumenrl.quantization.mxfp4 import MXFP4Linear

    torch.manual_seed(0)
    x = torch.randn(4, 100, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(512, 1024, device="cuda", dtype=torch.bfloat16) * 0.02).requires_grad_()
    dy = torch.randn(4, 100, 512, device="cuda", dtype=torch.bfloat16)
    MXFP4Linear.apply(x, w, True).backward(dy)
    xr, wr = x.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
    torch.nn.functional.linear(xr, wr).backward(dy)
    assert x.grad.shape == x.shape and w.grad.shape == w.shape
    assert _rrmse(x.grad, xr.grad) < 0.25
    assert _rrmse(w.grad, wr.grad) < 0.25
