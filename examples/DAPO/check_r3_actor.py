"""Run after check_atom_r3.py. EP8 same weights and sampled tokens, with vs without R3."""

import torch
import torch.distributed as dist

from lumenrl.core.protocol import DataProto


def check(engine, rank):
    rows = torch.load("/shm/atom_r3.pt", weights_only=True, map_location="cpu")[rank::8]
    lens = [len(p) + len(g) for p, g, _, _ in rows]
    ids = torch.zeros((len(rows), max(lens)), dtype=torch.long)
    am = torch.zeros_like(ids)
    mask = torch.zeros_like(ids)
    logged = torch.zeros_like(ids, dtype=torch.float32)
    for i, (p, g, lp, _) in enumerate(rows):
        ids[i, -lens[i] :] = torch.tensor(p + g)
        am[i, -lens[i] :] = 1
        mask[i, -len(g) :] = 1
        logged[i, -len(g) - 1 : -1] = torch.tensor(lp)
    batch = DataProto(
        tensors={"input_ids": ids, "attention_mask": am},
        ragged={"rollout_routing": [row[-1] for row in rows]},
        meta={},
    )
    target = mask.roll(-1, 1).bool()
    for measure in (True, False):
        engine._atom_replay.measure = measure
        old = engine.engine_compute_log_probs(batch)["log_probs"]
        d = (old - logged)[target].double()
        v = torch.stack(
            [
                d.sum(),
                d.abs().sum(),
                (d.expm1() - d).sum(),
                (d.abs() > 0.1).sum(),
                d.new_tensor(d.numel()),
            ]
        ).cuda()
        dist.all_reduce(v)
        if not rank:
            print(
                "R3_EVAL",
                "natural" if measure else "replay",
                "tokens",
                int(v[-1]),
                "signed/abs/k3/gt.1",
                (v[:-1] / v[-1]).tolist(),
                flush=True,
            )
        if measure:
            counts = torch.stack(engine._atom_replay.stats).sum(0)
            dist.all_reduce(counts)
            if not rank:
                print(
                    "ROUTES overlap/set_match/top1",
                    (
                        counts
                        / (
                            sum(
                                len(r[-1])
                                for r in torch.load(
                                    "/shm/atom_r3.pt", weights_only=True
                                )
                            )
                            * 48
                        )
                    ).tolist(),
                    flush=True,
                )
    batch.tensors.update(
        old_log_probs=old, response_mask=mask, advantages=torch.tensor([1.0, -1.0])
    )
    batch.meta.update(
        algorithm="dapo",
        temperature=1.0,
        dp_size=8,
        global_batch_size=16,
        batch_num_tokens=int(v[-1]),
        algo_config={"dapo": {"loss_agg_mode": "token-mean"}},
    )
    result = engine.engine_update_policy(batch)
    if not rank:
        print("R3_UPDATE", result, flush=True)
