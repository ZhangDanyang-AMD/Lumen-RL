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


@gpu
@pytest.mark.parametrize("m", [1, 15, 16, 77, 256, 1024])
def test_preshuffled_linear_is_bit_exact(m: int) -> None:
    from lumenrl.quantization import mxfp4

    torch.manual_seed(42)
    x = torch.randn(m, 4096, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(6144, 4096, device="cuda", dtype=torch.bfloat16) * 0.02
    wp, ws = mxfp4.quantize(w)
    w_asm, ws_asm = mxfp4.quantize_weight_preshuffled(w)
    for resq in (False, True):
        expected = mxfp4.linear(x, wp, ws, resq)
        actual = mxfp4.linear_preshuffled(x, w_asm, ws_asm, resq)
        assert torch.equal(actual, expected)


@gpu
def test_merged_qkv_and_gate_up_step_cache() -> None:
    from lumenrl.quantization.mxfp4 import (
        MXFP4Linear,
        MXFP4Merged2Linear,
        MXFP4Merged3Linear,
        mxfp4_step_weight_cache,
    )

    torch.manual_seed(0)
    x = torch.randn(2, 160, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wq = (torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16) * 0.02).requires_grad_()
    wk = (torch.randn(256, 1024, device="cuda", dtype=torch.bfloat16) * 0.02).requires_grad_()
    wv = (torch.randn(256, 1024, device="cuda", dtype=torch.bfloat16) * 0.02).requires_grad_()
    dyq = torch.randn(2, 160, 1024, device="cuda", dtype=torch.bfloat16)
    dyk = torch.randn(2, 160, 256, device="cuda", dtype=torch.bfloat16)
    dyv = torch.randn(2, 160, 256, device="cuda", dtype=torch.bfloat16)

    slot3: dict = {}
    with mxfp4_step_weight_cache():
        q1, k1, v1 = MXFP4Merged3Linear.apply(x, wq, wk, wv, True, slot3)
        assert "fwd" in slot3
        (q1 * dyq).sum().add((k1 * dyk).sum()).add((v1 * dyv).sum()).backward()
        assert "bwd" in slot3
    assert len(slot3) == 0  # released on context exit

    q_ref = MXFP4Linear.apply(x.detach(), wq.detach(), True)
    k_ref = MXFP4Linear.apply(x.detach(), wk.detach(), True)
    v_ref = MXFP4Linear.apply(x.detach(), wv.detach(), True)
    assert torch.equal(q1, q_ref) and torch.equal(k1, k_ref) and torch.equal(v1, v_ref)

    slot2: dict = {}
    with mxfp4_step_weight_cache():
        g1, u1 = MXFP4Merged2Linear.apply(x.detach().requires_grad_(), wq.detach().requires_grad_(), wk.detach().requires_grad_(), True, slot2)
        (g1.sum() + u1.sum()).backward()
    assert len(slot2) == 0


@gpu
def test_fused_rmsnorm_and_swiglu_match_reference() -> None:
    import torch.nn.functional as F
    from lumenrl.quantization.mxfp4_kernels import FusedRMSNormFn, FusedSwiGLUFn

    torch.manual_seed(3)
    x = torch.randn(512, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.ones(4096, device="cuda", dtype=torch.bfloat16) * 1.1
    w.requires_grad_(True)
    dy = torch.randn_like(x)

    xr, wr = x.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
    xf = xr.float()
    yr = (wr * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16))
    yr.backward(dy)

    yf = FusedRMSNormFn.apply(x, w, 1e-6)
    yf.backward(dy)
    assert _rrmse(yf.detach(), yr.detach()) < 1e-3 and _rrmse(x.grad, xr.grad) < 5e-3 and _rrmse(w.grad, wr.grad) < 5e-3

    g = torch.randn(512, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    u = torch.randn(512, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gr, ur = g.detach().clone().requires_grad_(), u.detach().clone().requires_grad_()
    ds = torch.randn_like(g)
    sr = F.silu(gr) * ur
    sr.backward(ds)
    sf = FusedSwiGLUFn.apply(g, u)
    sf.backward(ds)
    assert torch.equal(sf, sr) and _rrmse(g.grad, gr.grad) < 5e-3 and _rrmse(u.grad, ur.grad) < 5e-3


@gpu
def test_fused_rope_matches_hf_reference() -> None:
    from lumenrl.quantization.mxfp4_kernels import FusedRoPEFn

    torch.manual_seed(7)
    B, Hq, Hk, S, D = 1, 32, 8, 257, 128
    q = torch.randn(B, Hq, S, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, Hk, S, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cos = torch.randn(B, S, D, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(B, S, D, device="cuda", dtype=torch.bfloat16)
    dq_out = torch.randn_like(q)
    dk_out = torch.randn_like(k)

    def _rot_half(t: torch.Tensor) -> torch.Tensor:
        t1, t2 = t[..., : D // 2], t[..., D // 2 :]
        return torch.cat((-t2, t1), dim=-1)

    qr, kr = q.detach().clone().requires_grad_(), k.detach().clone().requires_grad_()
    cu, su = cos.unsqueeze(1), sin.unsqueeze(1)
    q_ref = (qr * cu) + (_rot_half(qr) * su)
    k_ref = (kr * cu) + (_rot_half(kr) * su)
    torch.autograd.backward((q_ref, k_ref), (dq_out, dk_out))

    q_f, k_f = FusedRoPEFn.apply(q, k, cos, sin)
    torch.autograd.backward((q_f, k_f), (dq_out, dk_out))
    assert torch.equal(q_f, q_ref) and torch.equal(k_f, k_ref)
    assert torch.equal(q.grad, qr.grad) and torch.equal(k.grad, kr.grad)


@gpu
def test_suffix_propose_and_dirac_q_kernels() -> None:
    from lumenrl.engine.inference.suffix_drafter import (
        _suffix_propose_kernel,
        _write_dirac_q_kernel,
    )

    bs, mtp_k, max_hist, q_stride = 2, 3, 256, 16
    # Row 0: repeating pattern [10, 20, 30, 40, 50, 10, 20, 30, 40] + next=50 -> should propose [10, 20, 30]
    p0 = [10, 20, 30, 40, 50, 10, 20, 30, 40]
    p1 = [1, 2, 3, 4, 5, 6]
    target_ids = torch.tensor(p0 + p1, dtype=torch.int32, device="cuda")
    target_pos = torch.tensor(list(range(len(p0))) + list(range(len(p1))), dtype=torch.int64, device="cuda")
    cu_seq = torch.tensor([0, len(p0), len(p0) + len(p1)], dtype=torch.int32, device="cuda")
    last_idx = torch.tensor([len(p0) - 1, len(p0) + len(p1) - 1], dtype=torch.int64, device="cuda")
    next_ids = torch.tensor([50, 7], dtype=torch.int32, device="cuda")
    q_row_base = torch.tensor([0, mtp_k], dtype=torch.int32, device="cuda")

    hist = torch.zeros((4, max_hist), dtype=torch.int32, device="cuda")
    hist_lens = torch.zeros((4,), dtype=torch.int32, device="cuda")
    out_draft = torch.empty((bs, mtp_k), dtype=torch.int32, device="cuda")
    q_ids = torch.zeros((4 * mtp_k, q_stride), dtype=torch.int32, device="cuda")
    q_probs = torch.zeros((4 * mtp_k, q_stride), dtype=torch.float32, device="cuda")
    q_meta = torch.zeros((4 * mtp_k, 2), dtype=torch.int32, device="cuda")

    _suffix_propose_kernel[(bs,)](
        target_ids, target_pos, cu_seq, last_idx, next_ids, q_row_base,
        hist, hist_lens, out_draft, q_ids, q_probs, q_meta,
        int(target_ids.numel()),
        NUM_SLOTS=4, MAX_HIST=max_hist, MTP_K=mtp_k, Q_STRIDE=q_stride, BLOCK_SCAN=64, DO_SCAN=True,
        num_warps=4,
    )
    assert out_draft[0].tolist() == [10, 20, 30]
    assert q_ids[0, 0].item() == 10 and q_probs[0, 0].item() == 1.0 and q_meta[0].tolist() == [1, 0]

    custom_draft = torch.tensor([[111, 222, 333], [444, 555, 666]], dtype=torch.int32, device="cuda")
    _write_dirac_q_kernel[(bs,)](
        custom_draft, q_row_base, q_ids, q_probs, q_meta,
        MTP_K=mtp_k, Q_STRIDE=q_stride, num_warps=1,
    )
    assert q_ids[0, 0].item() == 111 and q_ids[1, 0].item() == 222 and q_ids[2, 0].item() == 333
