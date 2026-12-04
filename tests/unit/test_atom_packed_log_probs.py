"""ATOM-aligned packed logprobs preserve boundaries, raw precision, and gradients."""
import pytest
import torch
from lumenrl.engine.training import packing


@pytest.fixture(autouse=True)
def isolated_vocabulary_contract(monkeypatch):
    monkeypatch.delenv('LUMENRL_ATOM_TRUE_VOCAB_SIZE', raising=False)


def test_raw_fp32_formula_and_gradients(monkeypatch):
    monkeypatch.setenv('LUMENRL_ATOM_OP_ALIGNMENT', '1')
    monkeypatch.setenv('LUMENRL_ATOM_TRUE_VOCAB_SIZE', '13')
    torch.manual_seed(7)
    logits = torch.randn(9, 13, dtype=torch.bfloat16).requires_grad_()
    reference = logits.detach().clone().requires_grad_()
    ids = torch.tensor([2, 1, 4, 3, 8, 2, 9, 7, 5])
    cu = torch.tensor([0, 3, 4, 9], dtype=torch.int32)
    keep = torch.tensor([True, True, False, False, True, True, True, True, False])
    expected = reference.float().log_softmax(-1).gather(-1, torch.roll(ids, -1)[:, None]).squeeze(-1)[keep]
    actual = packing.packed_token_log_probs(logits, ids, cu, temperature=0.6)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(logits.grad, reference.grad, rtol=0, atol=0)
    assert torch.equal(logits.grad[~keep], torch.zeros_like(logits.grad[~keep]))


def test_chunk_boundaries_and_entropy(monkeypatch):
    monkeypatch.setenv('LUMENRL_ATOM_OP_ALIGNMENT', '1')
    monkeypatch.setenv('LUMENRL_ATOM_TRUE_VOCAB_SIZE', '17')
    torch.manual_seed(11)
    z = torch.randn(519, 17, dtype=torch.bfloat16)
    ids = torch.arange(519) % 17
    cu = torch.tensor([0, 255, 258, 519], dtype=torch.int32)
    keep = torch.ones(519, dtype=torch.bool)
    keep[cu[1:].long() - 1] = False
    ref = z.float().log_softmax(-1)
    expected = ref.gather(-1, torch.roll(ids, -1)[:, None]).squeeze(-1)[keep]
    actual = packing.packed_token_log_probs(z, ids, cu, temperature=0.6)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    entropy = packing.packed_token_entropy(z, cu, temperature=0.6, upcast=False)
    expected_entropy = -(ref.exp() * ref).sum(-1)[keep]
    torch.testing.assert_close(entropy, expected_entropy)


def test_default_keeps_temperature_contract(monkeypatch):
    monkeypatch.delenv('LUMENRL_ATOM_OP_ALIGNMENT', raising=False)
    z = torch.tensor([[1., 3., 2.], [2., 0., 1.], [1., 0., 2.]])
    ids = torch.tensor([0, 2, 1])
    cu = torch.tensor([0, 3], dtype=torch.int32)
    expected = (z[:2] / 0.6).log_softmax(-1).gather(-1, ids[1:, None]).squeeze(-1)
    torch.testing.assert_close(packing.packed_token_log_probs(z, ids, cu, temperature=0.6), expected)


def test_padded_vocabulary_matches_atom_mask_and_has_zero_tail_gradient(monkeypatch):
    monkeypatch.setenv('LUMENRL_ATOM_OP_ALIGNMENT', '1')
    monkeypatch.setenv('LUMENRL_ATOM_TRUE_VOCAB_SIZE', '11')
    z = torch.randn(5, 13)
    z[:, 11:] = 1000.0
    z.requires_grad_()
    untouched = z.detach().clone()
    ref = z.detach().clone().requires_grad_()
    ids = torch.tensor([1, 2, 0, 3, 7])
    cu = torch.tensor([0, 3, 5], dtype=torch.int32)
    keep = torch.tensor([True, True, False, True, False])
    mask = torch.arange(13) >= 11
    logp = ref.masked_fill(mask, float('-inf')).log_softmax(-1)
    expected = logp.gather(-1, torch.roll(ids, -1)[:, None]).squeeze(-1)[keep]
    actual = packing.packed_token_log_probs(z, ids, cu)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(z.grad, ref.grad, rtol=0, atol=0)
    assert torch.equal(z.grad[:, 11:], torch.zeros_like(z.grad[:, 11:]))
    assert torch.equal(z, untouched)
    entropy = packing.packed_token_entropy(z, cu)
    real_lp = z.detach()[:, :11].log_softmax(-1)
    expected_entropy = -(real_lp.exp() * real_lp).sum(-1)[keep]
    assert torch.isfinite(entropy).all()
    torch.testing.assert_close(entropy, expected_entropy)
    with pytest.raises(ValueError, match='true vocabulary'):
        packing.packed_token_log_probs(z, torch.tensor([1, 2, 12, 3, 7]), cu)


def test_alignment_requires_resolved_vocabulary(monkeypatch):
    monkeypatch.setenv('LUMENRL_ATOM_OP_ALIGNMENT', '1')
    with pytest.raises(RuntimeError, match='resolved true vocabulary'):
        packing.packed_token_log_probs(torch.randn(3, 5), torch.tensor([1, 2, 3]), torch.tensor([0, 3]))
