# SPDX-License-Identifier: MIT
"""Dynamic sampling must not re-pair ``rollout_log_probs`` onto other sequences.

``_collect_rollout_batch`` over-samples prompt groups, drops the groups whose
accuracy has no variance, and concatenates what survived across rounds. Every
container (sequences, mask, rewards, prompt lengths, ground truths, ragged
extras, rollout log-probs) describes the same rows in the same order, and the
final truncation to ``train_global_batch_size`` rows used to slice each
container on its own. ``rollout_log_probs`` was additionally appended under an
extra ``lp is not None`` condition, so one round without log-probs shifted every
later log-prob row onto a different sequence -- silently, because the only
downstream guard is a shape check and the row count can still come out right
after truncation.

The damage that produces is invisible to the actor-side ``mismatch/*`` metrics
(they re-pair the rows themselves) and shows up only in the trainer-side
``rollout_corr/*`` family, as a handful of tokens whose log-prob differs by
whole nats while the mean difference stays at 1e-8.

Pure CPU: no GPU, no engine, no tokenizer. The assertions live in ``_check_*``
functions that take the implementation under test, so the same bodies can be run
against the pre-fix code as a negative control (see
``rack65-staging/pairing-fix/local_verify.py``).
"""

from __future__ import annotations

import pytest
import torch

G = 2  # generations per prompt group
PAD = 7  # a pad id that cannot be confused with a fingerprint


def fingerprint(round_index: int, row: int) -> int:
    """A value unique to one row of one round."""
    return 1000 * (round_index + 1) + 10 * row + 1


def make_round(round_index: int, rows: int, width: int, *, with_lp: bool = True,
               lp_width: int | None = None) -> dict:
    """One round's kept rows, every container stamped with the row fingerprint.

    Sequences are left-padded (real tokens at the right end), which is what both
    rollout builders emit, so the fingerprint is written into the right-hand
    ``width - 2`` columns and the left columns stay pad.
    """
    seqs = torch.full((rows, width), PAD, dtype=torch.long)
    mask = torch.zeros((rows, width), dtype=torch.long)
    rewards = torch.zeros((rows,), dtype=torch.float32)
    lp = None
    if with_lp:
        lp = torch.zeros((rows, lp_width if lp_width is not None else width - 1),
                         dtype=torch.float32)
    for i in range(rows):
        f = fingerprint(round_index, i)
        seqs[i, 2:] = f
        mask[i, 2:] = 1
        rewards[i] = float(f)
        if lp is not None:
            lp[i, 1:] = float(f)
    return {
        "seqs": seqs,
        "mask": mask,
        "rewards": rewards,
        "lp": lp,
        "plen": [fingerprint(round_index, i) for i in range(rows)],
        "gts": [f"gt-{fingerprint(round_index, i)}" for i in range(rows)],
        "ragged": {"rollout_routing": [fingerprint(round_index, i) for i in range(rows)]},
    }


def three_rounds(**kwargs) -> list[dict]:
    """Three rounds of different widths; round 1 is the widest, so the others
    must be widened on their left edge and keep their right-hand fingerprints."""
    return [
        make_round(0, rows=4, width=10, **kwargs),
        make_round(1, rows=2, width=14, **kwargs),
        make_round(2, rows=4, width=8, **kwargs),
    ]


# --------------------------------------------------------------------------- #
# Assertion bodies, parameterised by the implementation under test.
# --------------------------------------------------------------------------- #

def _check_rows_stay_with_their_logprobs(assemble) -> None:
    """Every kept row's log-probs must carry that row's own fingerprint."""
    rounds = three_rounds()
    keep_rows = 8  # 4 prompt groups of G=2; the 10 accumulated rows must be cut
    out = assemble(rounds, keep_rows=keep_rows, pad_id=PAD)

    seqs, lp = out["sequences"], out["rollout_lp"]
    assert seqs.shape[0] == keep_rows, seqs.shape
    assert lp is not None and lp.shape == (keep_rows, seqs.shape[1] - 1), lp.shape

    expected = [fingerprint(0, i) for i in range(4)] \
        + [fingerprint(1, i) for i in range(2)] \
        + [fingerprint(2, i) for i in range(2)]
    for k, f in enumerate(expected):
        assert int(seqs[k, -1]) == f, f"row {k}: sequence came from {int(seqs[k, -1])}, want {f}"
        assert float(lp[k, -1]) == float(f), (
            f"row {k}: rollout_log_probs came from row {float(lp[k, -1])} "
            f"but the sequence is row {f} -- the pairing is wrong"
        )
        assert float(out["rewards"][k]) == float(f)
        assert out["prompt_lengths"][k] == f
        assert out["gts"][k] == f"gt-{f}"
        assert out["ragged"]["rollout_routing"][k] == f


def _check_mixed_logprob_rounds_are_rejected(assemble) -> None:
    """A round that kept rows but produced no log-probs has no safe reading.

    This is the configuration that caused the real damage: rounds 0 and 2 carry
    log-probs, round 1 does not, and after truncation the row counts still agree,
    so nothing downstream notices that every log-prob row past the first four
    belongs to a different sequence.
    """
    rounds = three_rounds()
    rounds[1]["lp"] = None
    with pytest.raises(RuntimeError, match="log-probs"):
        assemble(rounds, keep_rows=8, pad_id=PAD)


def _check_mixed_logprob_rounds_never_mispair(assemble) -> None:
    """The decisive case: refuse the input, or pair it correctly. Never both wrong.

    Rounds 0 and 2 carry log-probs, round 1 does not. The accumulated log-prob
    rows then number 8 while the sequences number 10; after truncating to 8 the
    shapes agree, so a shape check downstream sees nothing wrong -- but log-prob
    row 4 belongs to round 2 while sequence row 4 belongs to round 1.

    Raising is the correct answer. Returning correctly paired rows would also be
    acceptable. Returning mis-paired rows is the bug, and this is what catches it.
    """
    rounds = three_rounds()
    rounds[1]["lp"] = None
    try:
        out = assemble(rounds, keep_rows=8, pad_id=PAD)
    except RuntimeError:
        return
    seqs, lp = out["sequences"], out["rollout_lp"]
    if lp is None:
        return
    bad = [
        (k, int(seqs[k, -1]), float(lp[k, -1]))
        for k in range(seqs.shape[0])
        if float(lp[k, -1]) != float(int(seqs[k, -1]))
    ]
    assert not bad, (
        "rollout_log_probs were paired with the wrong sequences and no error was "
        f"raised; (row, sequence_fingerprint, logprob_fingerprint) = {bad}"
    )


def _check_wrong_logprob_width_is_rejected(assemble) -> None:
    """Log-probs must be exactly one column narrower than their sequences.

    Both rollout builders emit ``[rows, sequence_width - 1]`` right-aligned. A
    different width would make the left-pad shift the log-probs against their
    tokens by a constant offset instead of aligning them.
    """
    rounds = three_rounds()
    rounds[0] = make_round(0, rows=4, width=10, lp_width=10)
    with pytest.raises(RuntimeError, match="columns wide"):
        assemble(rounds, keep_rows=8, pad_id=PAD)


def _check_desynced_container_is_rejected(assemble) -> None:
    """A container that fell out of step must raise, not re-pair rows."""
    rounds = three_rounds()
    rounds[2]["plen"] = rounds[2]["plen"][:-1]
    with pytest.raises(RuntimeError, match="plen"):
        assemble(rounds, keep_rows=8, pad_id=PAD)


def _check_single_round_is_unchanged(assemble, reference) -> None:
    """The no-regeneration case must be byte-for-byte what it was before.

    A single round is the overwhelmingly common case (and the only one a run with
    ``dynamic_sampling: false`` can take), so the fix must not perturb it.
    """
    for keep_rows in (4, 2):
        got = assemble([make_round(0, rows=4, width=10)], keep_rows=keep_rows, pad_id=PAD)
        want = reference([make_round(0, rows=4, width=10)], keep_rows=keep_rows, pad_id=PAD)
        assert torch.equal(got["sequences"], want["sequences"])
        assert torch.equal(got["seq_mask"], want["seq_mask"])
        assert torch.equal(got["rewards"], want["rewards"])
        assert torch.equal(got["rollout_lp"], want["rollout_lp"])
        assert got["prompt_lengths"] == want["prompt_lengths"]
        assert got["gts"] == want["gts"]
        assert got["ragged"] == want["ragged"]


def _check_healthy_multi_round_is_unchanged(assemble, reference) -> None:
    """When every round carries log-probs the old code was already correct, so
    the fix must reproduce it exactly."""
    got = assemble(three_rounds(), keep_rows=8, pad_id=PAD)
    want = reference(three_rounds(), keep_rows=8, pad_id=PAD)
    assert torch.equal(got["sequences"], want["sequences"])
    assert torch.equal(got["seq_mask"], want["seq_mask"])
    assert torch.equal(got["rewards"], want["rewards"])
    assert torch.equal(got["rollout_lp"], want["rollout_lp"])
    assert got["prompt_lengths"] == want["prompt_lengths"]
    assert got["gts"] == want["gts"]
    assert got["ragged"] == want["ragged"]


# --------------------------------------------------------------------------- #
# pytest entry points
# --------------------------------------------------------------------------- #

def _impl():
    from lumenrl.trainer.rl_trainer import _assemble_filtered_rounds

    return _assemble_filtered_rounds


def test_rows_stay_with_their_logprobs() -> None:
    _check_rows_stay_with_their_logprobs(_impl())


def test_row_identities_are_reported() -> None:
    """The kept rows are named, so a caller can see which round they came from."""
    out = _impl()(three_rounds(), keep_rows=8, pad_id=PAD)
    assert out["row_ids"] == [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (2, 0), (2, 1)]


def test_mixed_logprob_rounds_are_rejected() -> None:
    _check_mixed_logprob_rounds_are_rejected(_impl())


def test_mixed_logprob_rounds_never_mispair() -> None:
    _check_mixed_logprob_rounds_never_mispair(_impl())


def test_wrong_logprob_width_is_rejected() -> None:
    _check_wrong_logprob_width_is_rejected(_impl())


def test_desynced_container_is_rejected() -> None:
    _check_desynced_container_is_rejected(_impl())


def test_single_round_is_unchanged() -> None:
    from lumenrl.tests._legacy_round_assembly import legacy_assemble

    _check_single_round_is_unchanged(_impl(), legacy_assemble)


def test_healthy_multi_round_is_unchanged() -> None:
    from lumenrl.tests._legacy_round_assembly import legacy_assemble

    _check_healthy_multi_round_is_unchanged(_impl(), legacy_assemble)
