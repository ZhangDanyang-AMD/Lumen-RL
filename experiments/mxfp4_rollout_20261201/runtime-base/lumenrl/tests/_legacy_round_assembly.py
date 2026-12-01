# SPDX-License-Identifier: MIT
"""The pre-fix dynamic-sampling assembly, transcribed for comparison.

This is a faithful copy of what ``_collect_rollout_batch`` did inline before
``_assemble_filtered_rounds`` existed (Lumen-RL ``9cc021f``,
``lumenrl/trainer/rl_trainer.py`` lines 2661-2707): the per-round containers are
appended in separate lists, ``acc_lp`` under an extra ``lp is not None``
condition, then each list is concatenated and sliced with its own
``[:keep_rows]``.

It exists for two reasons:

* as the reference the fix is compared against, so the single-round path and the
  healthy multi-round path can be shown to be unchanged;
* as a negative control, so the test suite can be run against the old behaviour
  and seen to fail. A test that cannot fail proves nothing.

Nothing in the product imports this module.
"""

from __future__ import annotations

from typing import Any

import torch


def _lpad(t: torch.Tensor, width: int, value: float) -> torch.Tensor:
    if t.shape[1] >= width:
        return t[:, t.shape[1] - width:]
    pad = torch.full((t.shape[0], width - t.shape[1]), value, dtype=t.dtype, device=t.device)
    return torch.cat([pad, t], dim=1)


def legacy_assemble(rounds: list[dict[str, Any]], keep_rows: int, pad_id: int) -> dict[str, Any]:
    """Reproduce the pre-fix accumulate-then-slice behaviour."""
    acc_rows: list[torch.Tensor] = []
    acc_mask: list[torch.Tensor] = []
    acc_lp: list[torch.Tensor] = []
    acc_rewards: list[torch.Tensor] = []
    acc_plen: list[int] = []
    acc_gts: list[str] = []
    acc_ragged: dict[str, list[Any]] = {}

    want_lp = any(r.get("lp") is not None for r in rounds)
    for r in rounds:
        acc_rows.append(r["seqs"])
        acc_mask.append(r["mask"])
        acc_rewards.append(r["rewards"])
        # The bug: guarded by `lp is not None` while everything else is not.
        if want_lp and r.get("lp") is not None:
            acc_lp.append(r["lp"])
        acc_plen.extend(r["plen"])
        acc_gts.extend(r["gts"])
        for key, vals in (r.get("ragged") or {}).items():
            acc_ragged.setdefault(key, []).extend(vals)

    s_max = max(t.shape[1] for t in acc_rows)
    sequences = torch.cat([_lpad(t, s_max, pad_id) for t in acc_rows], dim=0)
    seq_mask = torch.cat([_lpad(t, s_max, 0) for t in acc_mask], dim=0)
    rewards = torch.cat(acc_rewards, dim=0)
    rollout_lp = torch.cat([_lpad(t, s_max - 1, 0.0) for t in acc_lp], dim=0) if acc_lp else None

    sequences = sequences[:keep_rows]
    seq_mask = seq_mask[:keep_rows]
    rewards = rewards[:keep_rows]
    prompt_lengths = acc_plen[:keep_rows]
    gts = acc_gts[:keep_rows]
    ragged = {k: v[:keep_rows] for k, v in acc_ragged.items()}
    if rollout_lp is not None:
        rollout_lp = rollout_lp[:keep_rows]

    return {
        "sequences": sequences,
        "seq_mask": seq_mask,
        "rewards": rewards,
        "rollout_lp": rollout_lp,
        "prompt_lengths": prompt_lengths,
        "gts": gts,
        "ragged": ragged,
        # The old code tracked no identities; synthesised here so the assertions
        # can run unchanged against both implementations.
        "row_ids": [(None, i) for i in range(sequences.shape[0])],
    }
