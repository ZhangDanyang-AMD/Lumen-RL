"""Unit tests for Bregman Score & Log-Partition Centering (BCSC) switch & math.

CPU-only, no GPU needed. Run: pytest lumenrl/tests/test_bregman_score_centering.py
"""
from __future__ import annotations

import os
import torch
import torch.nn.functional as F

from lumenrl.algorithms.bregman_score_centering import (
    apply_bcsc_group_advantage_and_is_calibration,
    bregman_score_centering_transform,
    is_bcsc_enabled,
)
from lumenrl.algorithms.rollout_correction import (
    compute_rollout_correction_and_add_to_batch,
    preset_bregman_score_centering,
)
from lumenrl.core.config import RolloutCorrectionConfig
from lumenrl.core.protocol import DataProto


def test_bcsc_switch_default_off_and_env_override(monkeypatch):
    monkeypatch.delenv("LUMENRL_BCSC_ENABLE", raising=False)
    cfg_off = RolloutCorrectionConfig()
    assert not is_bcsc_enabled(cfg_off)

    cfg_on = preset_bregman_score_centering()
    assert cfg_on.bcsc_enabled is True
    assert is_bcsc_enabled(cfg_on)

    monkeypatch.setenv("LUMENRL_BCSC_ENABLE", "1")
    assert is_bcsc_enabled(cfg_off)

    monkeypatch.setenv("LUMENRL_BCSC_ENABLE", "0")
    assert not is_bcsc_enabled(cfg_on)


def test_bcsc_exact_score_centering_gradient_and_zero_kl():
    """Verify exact gradient equivalence to Score Centering and zero KL at theta == theta_old."""
    torch.manual_seed(7)
    V = 64
    logits_p = torch.randn(1, 1, V, dtype=torch.float64, requires_grad=True)
    logits_q = logits_p.detach() + 0.05 * torch.randn(1, 1, V, dtype=torch.float64)

    log_p = F.log_softmax(logits_p, dim=-1)
    log_q = F.log_softmax(logits_q, dim=-1)
    y = int(torch.argmax(log_q[0, 0]).item())

    l_y = log_p[:, :, y]
    o_y = l_y.detach()
    b_y = log_q[:, :, y].detach()
    adv = torch.ones_like(o_y)
    mask = torch.ones_like(o_y)

    c_lp, c_old, _, diag = bregman_score_centering_transform(
        l_y, o_y, b_y, adv, mask, eps_hw=20.0, tau=5.0, rho_bound=10.0, group_size=1
    )

    # 1) At theta == theta_old, centered logp equals rollout logp identically -> KL == 0
    assert abs(float((b_y - c_lp).item())) < 1e-12
    assert abs(float((b_y - c_old).item())) < 1e-12
    assert abs(float(diag["bcsc_new_kl_sum"].item())) < 1e-12

    # 2) Differentiating log \tilde{p}_\theta(y) recovers exact binary Score Centering
    (grad_bcsc,) = torch.autograd.grad(c_lp.sum(), logits_p, retain_graph=True)

    p_y = o_y.exp()
    q_y = b_y.exp()
    expected_scale = (1.0 - q_y) / (1.0 - p_y)
    (grad_raw,) = torch.autograd.grad(l_y.sum(), logits_p)
    assert float((grad_bcsc - expected_scale * grad_raw).abs().max().item()) < 1e-11


def test_bcsc_rollout_correction_and_group_advantage_calibration(monkeypatch):
    monkeypatch.delenv("LUMENRL_BCSC_ENABLE", raising=False)
    torch.manual_seed(11)
    B, L, G = 8, 12, 4
    old_lp = -0.4 - 0.2 * torch.rand(B, L)
    roll_lp = old_lp + 0.03 * torch.randn(B, L)
    # Include an exact 0.0 unrecorded slot to ensure _clean_batch_logprobs parity
    roll_lp[0, 3] = 0.0
    mask = torch.ones(B, L)
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5, 1.2, -0.4, -0.4, -0.4]).unsqueeze(-1).expand(B, L).clone()

    batch_on = DataProto(
        tensors={
            "old_log_probs": old_lp.clone(),
            "rollout_log_probs": roll_lp.clone(),
            "response_mask": mask.clone(),
            "advantages": adv.clone(),
        }
    )
    cfg_on = preset_bregman_score_centering()
    batch_on, metrics_on = compute_rollout_correction_and_add_to_batch(batch_on, cfg_on)
    assert abs(metrics_on["rollout_corr/kl"]) < 1e-7
    assert abs(metrics_on["rollout_corr/k3_kl"]) < 1e-7

    apply_bcsc_group_advantage_and_is_calibration(
        batch_on.tensors, eps_hw=20.0, tau=5.0, group_size=G
    )
    # Group-wise weighted advantage mean must be 0
    cal_adv = batch_on.tensors["advantages"][:, 0].view(B // G, G)
    assert float(cal_adv.mean(dim=1).abs().max().item()) < 1e-6


def test_bcsc_surgical_ablation_modes_B_vs_C_vs_detach():
    """Verify Arm B (full: L_anchor - H_theta), Arm C (anchor_only: L_anchor), and detach_partition:
    1) At anchor theta == theta_old: ratio == 1.0 identically for B, C, and detach_partition;
       gradients differ between B and C (Score-Centered vs uncentered), while detach_partition == C gradient!
    2) Away from anchor (theta != theta_old): H_theta != 0, so B and detach_partition share identical
       forward log-ratio / clip fraction while differing from C; and B's gradient includes -grad H_theta!
    """
    torch.manual_seed(2026)
    B, L, V = 4, 16, 32
    logits_old = torch.randn(B, L, V, dtype=torch.float64)
    logits_q = logits_old + 0.25 * torch.randn(B, L, V, dtype=torch.float64)
    y = torch.randint(0, V, (B, L))
    mask = torch.ones(B, L, dtype=torch.float64)
    adv = torch.randn(B, L, dtype=torch.float64)

    o_y = F.log_softmax(logits_old, dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1).detach()
    b_y = F.log_softmax(logits_q, dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1).detach()

    # --- Check 1: At anchor theta == theta_old ---
    logits_a = logits_old.clone().requires_grad_(True)
    l_a = F.log_softmax(logits_a, dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)

    lp_B, old_B, _, _ = bregman_score_centering_transform(l_a, o_y, b_y, adv, mask, mode="full")
    lp_C, old_C, _, _ = bregman_score_centering_transform(l_a, o_y, b_y, adv, mask, mode="anchor_only")
    lp_D, old_D, _, _ = bregman_score_centering_transform(l_a, o_y, b_y, adv, mask, mode="detach_partition")

    # Anchor ratios are ALL identically 1.0!
    assert float((lp_B - old_B).abs().max().item()) < 1e-12
    assert float((lp_C - old_C).abs().max().item()) < 1e-12
    assert float((lp_D - old_D).abs().max().item()) < 1e-12
    assert float((old_B - old_C).abs().max().item()) == 0.0

    (g_B,) = torch.autograd.grad((lp_B * adv).sum(), logits_a, retain_graph=True)
    (g_C,) = torch.autograd.grad((lp_C * adv).sum(), logits_a, retain_graph=True)
    (g_D,) = torch.autograd.grad((lp_D * adv).sum(), logits_a)

    # B vs C gradients genuinely differ (by the Score-Centering Jacobian factor), while D == C at anchor!
    assert float((g_B - g_C).abs().max().item()) > 1e-3
    assert float((g_D - g_C).abs().max().item()) < 1e-12

    # --- Check 2: At updated checkpoint theta_new != theta_old ---
    logits_new = (logits_old + 0.35 * torch.randn(B, L, V, dtype=torch.float64)).requires_grad_(True)
    l_new = F.log_softmax(logits_new, dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)

    lp_B2, old_B2, _, _ = bregman_score_centering_transform(l_new, o_y, b_y, adv, mask, mode="full")
    lp_C2, old_C2, _, _ = bregman_score_centering_transform(l_new, o_y, b_y, adv, mask, mode="anchor_only")
    lp_D2, old_D2, _, _ = bregman_score_centering_transform(l_new, o_y, b_y, adv, mask, mode="detach_partition")

    ratio_B2 = torch.exp(lp_B2 - old_B2)
    ratio_C2 = torch.exp(lp_C2 - old_C2)
    ratio_D2 = torch.exp(lp_D2 - old_D2)

    # Away from anchor: B and D have identical forward ratios, and differ from C!
    assert float((ratio_B2 - ratio_D2).abs().max().item()) < 1e-12
    assert float((ratio_B2 - ratio_C2).abs().max().item()) > 1e-3

    # And B vs D gradients differ away from anchor because -H_theta contributes gradient in B!
    (g_B2,) = torch.autograd.grad((ratio_B2 * adv).sum(), logits_new, retain_graph=True)
    (g_D2,) = torch.autograd.grad((ratio_D2 * adv).sum(), logits_new)
    assert float((g_B2 - g_D2).abs().max().item()) > 1e-3


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
