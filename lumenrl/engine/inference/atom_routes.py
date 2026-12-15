"""TP1 Qwen3 ATOM route transport. One private tmpfs per replica, one writer.

Capture the logical IDs consumed by FusedMoE, not a recomputed router topk.
The graph writes into a stable device tensor. Snapshot the *current input*
rows before sampling: ATOM's sampled IDs can be deferred by one batch.
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import torch

ENV = "LUMENRL_ATOM_ROUTE_DIR"
ROW = np.dtype([("position", "<i4"), ("token", "<i4"), ("ids", "u1", (48, 8))])


def setup():
    tmp = tempfile.TemporaryDirectory(prefix="atom-r3-", dir="/dev/shm")
    os.environ[ENV] = tmp.name
    return tmp


def bind_outputs(engine):
    # Use the internal sequence ID; a single external ID may fan out n times.
    orig = engine.io_processor.postprocess

    def postprocess(*args, **kwargs):
        outputs = orig(*args, **kwargs)
        for seq_id, out in outputs.items():
            out["_route_seq_id"] = int(seq_id)
        return outputs

    engine.io_processor.postprocess = postprocess


def consume(directory, out, prompt):
    seq_id = out.pop("_route_seq_id")
    path = Path(directory) / str(int(seq_id))
    records = np.fromfile(path, dtype=ROW)
    path.unlink()
    tokens = (list(prompt) + list(out["token_ids"]))[:-1]
    n = len(tokens)
    if (
        not n
        or len(records) not in (n, n + 1)
        or not np.array_equal(records["position"][:n], np.arange(n))
    ):
        raise ValueError(
            f"R3 invalid position coverage for {seq_id}: {len(records)} vs {n}"
        )
    if not np.array_equal(records["token"][:n], tokens):
        raise ValueError(f"R3 input token mismatch for sequence {seq_id}")
    ids = records["ids"][:n].copy()
    if ids.max() >= 128:
        raise ValueError("Missing or invalid ATOM expert assignments")
    return ids


class Capture:
    def __init__(self, model, device, capacity):
        self.root = Path(os.environ[ENV])
        self.buf = torch.full((48, capacity, 8), 255, dtype=torch.uint8, device=device)
        experts = [layer.mlp.experts for layer in model.model.layers]
        if len(experts) != 48:
            raise ValueError("ATOM hard replay requires 48 Qwen3 MoE layers")
        for index, module in enumerate(experts):
            self._hook(module, index)

    def _hook(self, module, index):
        run = module._run_experts

        def capture(hidden_states, topk_weights, topk_ids, *args, **kwargs):
            self.buf[index, : topk_ids.size(0)].copy_(topk_ids)
            return run(hidden_states, topk_weights, topk_ids, *args, **kwargs)

        module._run_experts = capture

    def snapshot(self, batch, inputs, positions):
        lengths = batch.num_scheduled_tokens
        count = int(sum(lengths))
        if not count:
            return
        rows = np.empty(count, dtype=ROW)
        rows["ids"] = self.buf[:, :count].transpose(0, 1).contiguous().cpu().numpy()
        rows["token"], rows["position"] = (
            torch.stack((inputs[:count], positions[:count])).cpu().numpy()
        )
        start = 0
        for seq_id, length in zip(batch.req_ids, lengths, strict=True):
            end = start + int(length)
            if start != end:
                with (self.root / str(int(seq_id))).open(
                    "wb" if rows["position"][start] == 0 else "ab"
                ) as f:
                    f.write(rows[start:end].tobytes())
            start = end
