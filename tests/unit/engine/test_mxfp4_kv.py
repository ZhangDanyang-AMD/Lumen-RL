"""Dense MXFP4 KV cache: insert + decode vs a quantize/dequantize reference.

Run inside the ATOM image on one GPU:
    PYTHONPATH=/workspace/rl/Lumen-RL:/app/aiter-test \
    python -m pytest tests/unit/engine/test_mxfp4_kv.py -x -q
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")

from lumenrl.engine.inference import mxfp4_kv as kv  # noqa: E402


def _snr(ref: torch.Tensor, got: torch.Tensor) -> float:
    ref, got = ref.float(), got.float()
    p = ref.pow(2).mean()
    n = (ref - got).pow(2).mean()
    return float(10 * torch.log10(p / n.clamp_min(1e-12)))


def _alloc_pages(num_pages, hkv, device):
    return torch.zeros(num_pages, hkv, kv.PAGE_BYTES, dtype=torch.uint8, device=device)


@pytest.mark.parametrize("ctx", [1, 31, 128, 200, 517])
@pytest.mark.parametrize("hkv,h", [(8, 32), (2, 8)])
def test_decode_matches_reference(ctx, hkv, h):
    dev = "cuda"
    torch.manual_seed(0)
    s = 3  # sequences (decode: one query token each)
    scale = kv.HEAD_DIM ** -0.5
    k = torch.randn(ctx, hkv, kv.HEAD_DIM, dtype=torch.bfloat16, device=dev)
    v = torch.randn(ctx, hkv, kv.HEAD_DIM, dtype=torch.bfloat16, device=dev)
    q = torch.randn(s, h, kv.HEAD_DIM, dtype=torch.bfloat16, device=dev)

    npages = (ctx + kv.PAGE - 1) // kv.PAGE
    # Distinct physical pages per sequence so a bug crossing sequences shows up.
    k_pages = _alloc_pages(npages * s + 1, hkv, dev)
    v_pages = _alloc_pages(npages * s + 1, hkv, dev)
    block_table = torch.zeros(s, npages, dtype=torch.int32, device=dev)
    ref = torch.empty(s, h, kv.HEAD_DIM, dtype=torch.bfloat16, device=dev)
    for seq in range(s):
        phys = torch.arange(npages, device=dev, dtype=torch.int32) + seq * npages + 1
        block_table[seq] = phys
        slot = (phys[:, None] * kv.PAGE + torch.arange(kv.PAGE, device=dev)).reshape(-1)[:ctx]
        kv.insert_kv(k, v, k_pages, v_pages, slot.to(torch.int64))
        ref[seq] = kv.ref_attention(q[seq:seq + 1], k, v, scale)[0]

    seq_lens = torch.full((s,), ctx, dtype=torch.int32, device=dev)
    got = kv.dense_decode(q, k_pages, v_pages, block_table, seq_lens, hkv, scale)
    snr = _snr(ref, got)
    assert snr > 30.0, f"ctx={ctx} hkv={hkv} SNR={snr:.1f} dB too low"
