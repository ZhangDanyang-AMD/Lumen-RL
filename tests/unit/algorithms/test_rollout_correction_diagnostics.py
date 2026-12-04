from __future__ import annotations

import pytest
import torch

from lumenrl.algorithms.rollout_correction import compute_offpolicy_metrics


def test_offpolicy_token_diagnostics_mask_prompt_and_padding():
    old_log_prob = torch.tensor([[0.0, 0.0, 0.0, 0.0]])
    rollout_log_prob = torch.tensor([[0.001, -0.002, 100.0, -200.0]])
    response_mask = torch.tensor([[True, True, False, False]])

    metrics = compute_offpolicy_metrics(old_log_prob, rollout_log_prob, response_mask)

    assert metrics["token_abs_logprob_diff_max"] == pytest.approx(0.002)
    assert metrics["token_abs_logprob_diff_p99"] == pytest.approx(0.00199)
    assert metrics["token_abs_logprob_diff_p999"] == pytest.approx(0.001999)
    assert metrics["token_abs_logprob_diff_frac_gt_1e4"] == pytest.approx(1.0)
    assert metrics["token_abs_logprob_diff_tokens"] == 2


def test_offpolicy_token_diagnostics_report_empty_response_mask():
    old_log_prob = torch.zeros((1, 3))
    rollout_log_prob = torch.tensor([[100.0, -100.0, 1.0]])
    response_mask = torch.zeros((1, 3), dtype=torch.bool)

    metrics = compute_offpolicy_metrics(old_log_prob, rollout_log_prob, response_mask)

    assert metrics["token_abs_logprob_diff_tokens"] == 0
    assert metrics["token_abs_logprob_diff_max"] == 0.0
    assert metrics["token_abs_logprob_diff_p99"] == 0.0
    assert metrics["token_abs_logprob_diff_p999"] == 0.0
    assert metrics["token_abs_logprob_diff_frac_gt_1e4"] == 0.0
