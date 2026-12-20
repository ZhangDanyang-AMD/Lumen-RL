"""Unit tests for FFD micro-batch bin-packing, left-pad trimming, and partial-rollout PPO routing."""

from __future__ import annotations

import torch


def test_ffd_packing_and_left_pad_trim_preserve_exact_tokens(monkeypatch) -> None:
    from lumenrl.engine.training.fsdp_engine import FSDP2Engine

    monkeypatch.setenv("LUMENRL_FFD_PACKING", "1")
    monkeypatch.setenv("LUMENRL_TRIM_MICRO_PAD", "1")
    eng = FSDP2Engine.__new__(FSDP2Engine)

    B, S = 8, 128
    lens = [96, 20, 80, 16, 40, 12, 32, 8]
    pad_id = 0
    ids = torch.full((B, S), pad_id, dtype=torch.long)
    am = torch.zeros((B, S), dtype=torch.long)
    rm = torch.zeros((B, S), dtype=torch.float32)
    rlp = torch.zeros((B, S - 1), dtype=torch.float32)
    adv = torch.arange(1, B + 1, dtype=torch.float32)

    for i, ln in enumerate(lens):
        start = S - ln
        ids[i, start:] = torch.arange(100 + i * 200, 100 + i * 200 + ln)
        am[i, start:] = 1
        # Prompt is first 4 tokens, response is remaining ln - 4 tokens
        rm[i, start + 4 :] = 1.0
        rlp[i, start + 3 :] = -0.5 - 0.01 * i

    data = {
        "input_ids": ids,
        "attention_mask": am,
        "response_mask": rm,
        "rollout_log_probs": rlp,
        "advantages": adv,
        "use_packed_forward": True,
        "max_token_len_per_gpu": 110,
    }

    # 1) forward_only=True must preserve exact row order without FFD reordering
    fwd_bins = eng._prepare_micro_batches(data, forward_only=True)
    reconstructed_ids = torch.cat([b["input_ids"] for b in fwd_bins], dim=0)
    assert torch.equal(reconstructed_ids, ids)

    # 2) forward_only=False uses FFD (304 total tokens / 110 budget -> 3 bins instead of 5 sequential!)
    train_bins = eng._prepare_micro_batches(data, forward_only=False)
    assert len(train_bins) == 3

    # Verify every valid response token's (target_token_id, rollout_lp, advantage) tuple is 100% preserved
    expected_triples = []
    for i in range(B):
        m_shift = rm[i, 1:].bool()
        tgt = ids[i, 1:][m_shift].tolist()
        lp_v = rlp[i][m_shift].tolist()
        for t_id, l_val in zip(tgt, lp_v):
            expected_triples.append((round(float(adv[i].item()), 4), int(t_id), round(float(l_val), 5)))

    got_triples = []
    for mb in train_bins:
        mb_ids = mb["input_ids"]
        mb_rm = mb["response_mask"]
        mb_rlp = mb["rollout_log_probs"]
        mb_adv = mb["advantages"]
        assert mb_rlp.shape[1] == mb_ids.shape[1] - 1
        for r_i in range(mb_ids.shape[0]):
            m_shift = mb_rm[r_i, 1:].bool()
            tgt = mb_ids[r_i, 1:][m_shift].tolist()
            lp_v = mb_rlp[r_i][m_shift].tolist()
            for t_id, l_val in zip(tgt, lp_v):
                got_triples.append((round(float(mb_adv[r_i].item()), 4), int(t_id), round(float(l_val), 5)))

    assert sorted(got_triples) == sorted(expected_triples)


def test_partial_rollout_onpolicy_mask_routing() -> None:
    from lumenrl.workers.actor_worker import LumenActorWorker

    worker = LumenActorWorker.__new__(LumenActorWorker)
    worker._engine = None
    worker._pol_meta = {
        "algorithm": "dapo",
        "fuse_onpolicy_old_lp": True,
        "rollout_is_level": "token",
        "rollout_is_upper": 2.0,
        "rollout_is_lower": None,
        "batch_num_tokens": 8,
        "dp_size": 1,
        "algo_config": {"dapo": {"clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "clip_ratio_c": 10.0}},
    }

    # Row 0: on-policy (onpolicy_mask=1.0), Row 1: carried-over (onpolicy_mask=0.0) with large drift
    logp = torch.tensor([[-1.0, -1.0, -1.0, -1.0], [-0.1, -0.1, -0.1, -0.1]], requires_grad=True)
    rlp = torch.tensor([[-1.05, -1.05, -1.05, -1.05], [-2.0, -2.0, -2.0, -2.0]])
    rm = torch.ones((2, 5), dtype=torch.float32)
    adv = torch.tensor([1.0, 1.0])
    onp = torch.tensor([1.0, 0.0])

    loss, _ = worker._policy_loss_fn(
        {"log_probs": logp},
        {
            "response_mask": rm,
            "rollout_log_probs": rlp,
            "advantages": adv,
            "onpolicy_mask": onp,
        },
    )
    loss.backward()
    # Row 0 (on-policy, ratio=1.0 inside clip): nonzero gradient!
    assert logp.grad[0].abs().sum().item() > 0.1
    # Row 1 (carried-over, exp(-0.1 - (-2.0)) = exp(1.9) = 6.68 > 1.28 with positive advantage):
    # PPO trust-region upper clip [1 + 0.28] MUST clip gradient to 0!
    assert logp.grad[1].abs().sum().item() == 0.0


def test_mxfp4_wgrad_non256_row_alignment() -> None:
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm required for MXFP4 GEMM")

    import torch.nn.functional as F
    from lumenrl.quantization.mxfp4 import (
        MXFP4Linear,
        MXFP4Merged2Linear,
        mxfp4_step_weight_cache,
    )

    torch.manual_seed(42)
    M, K, N = 9760, 4096, 12288  # M % 256 == 32 (previously triggered 7.4x Triton fallback)
    x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    w1 = torch.randn(N, K, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    w2 = torch.randn(N, K, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    dy1 = torch.randn(M, N, dtype=torch.bfloat16, device="cuda")
    dy2 = torch.randn(M, N, dtype=torch.bfloat16, device="cuda")

    slot: dict = {}
    with mxfp4_step_weight_cache():
        with torch.no_grad():
            g_ng, u_ng = MXFP4Merged2Linear.apply(x, w1, w2, True, slot)
            y_single_ng = MXFP4Linear.apply(x, w1, True, {})
        g, u = MXFP4Merged2Linear.apply(x, w1, w2, True, slot)
        assert torch.equal(g_ng, g.detach())
        assert torch.equal(u_ng, u.detach())
        assert torch.allclose(y_single_ng, g_ng, atol=2e-2, rtol=2e-2)
        torch.autograd.backward((g, u), (dy1, dy2))

    dx_ref = dy1.float() @ w1.float() + dy2.float() @ w2.float()
    dw1_ref = dy1.float().t() @ x.float()
    dw2_ref = dy2.float().t() @ x.float()
    assert F.cosine_similarity(x.grad.float().flatten(), dx_ref.flatten(), dim=0).item() > 0.97
    assert F.cosine_similarity(w1.grad.float().flatten(), dw1_ref.flatten(), dim=0).item() > 0.97
    assert F.cosine_similarity(w2.grad.float().flatten(), dw2_ref.flatten(), dim=0).item() > 0.97


def test_bucketed_shm_weight_transfer_roundtrip() -> None:
    import asyncio
    import threading
    import uuid
    from lumenrl.engine.inference.bucketed_weight_transfer import (
        BucketedWeightReceiver,
        BucketedWeightSender,
    )

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sock = f"ipc:///tmp/test_lumen_shm_{uuid.uuid4().hex[:10]}.sock"
    t_a = torch.arange(0, 65536, dtype=torch.float32, device=dev).to(torch.bfloat16).view(256, 256)
    t_b = torch.randn(128, 512, dtype=torch.bfloat16, device=dev)
    received: dict[str, torch.Tensor] = {}

    def _recv_worker() -> None:
        r = BucketedWeightReceiver(zmq_handle=sock, device=dev, use_shm=True, expected_version=7)
        r.receive_weights(lambda items: received.update({k: v.clone() for k, v in items}))

    th = threading.Thread(target=_recv_worker, daemon=True)
    th.start()
    s = BucketedWeightSender(
        zmq_handle=sock, bucket_size_mb=8, use_shm=True, version=7,
        gc_collect=False, double_buffer=False,
    )
    asyncio.run(s.async_send_weights([("w_a", t_a), ("w_b", t_b)]))
    th.join(timeout=10.0)
    assert torch.equal(received["w_a"], t_a)
    assert torch.equal(received["w_b"], t_b)


def test_compact_resq_and_pack_merged_dys_bit_exact() -> None:
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm required for Triton MXFP4 kernels")

    from lumenrl.quantization.mxfp4_kernels import (
        pack_merged_dys_padded,
        resq_quantize,
        resq_quantize_preshuffled,
        shuffle_scale_fast,
    )

    for m in (1, 15, 16, 17, 31, 32, 33, 255, 256, 257, 1023):
        x = torch.randn(m, 4096, dtype=torch.bfloat16, device="cuda")
        sp_ref, ss_ref = resq_quantize(x)
        sp_got, ss_got, raw_got = resq_quantize_preshuffled(x, pad_packed_32=True, need_raw_main_scale=True)
        assert torch.equal(sp_got[: 2 * m], sp_ref)
        assert torch.equal(raw_got, ss_ref[:m])
        if 2 * m >= 32:
            assert torch.equal(ss_got, shuffle_scale_fast(ss_ref))

    for sizes in ((12288, 12288), (4096, 1024, 1024)):
        m, rows = 960, 1024
        dys = tuple(torch.randn(m, s, dtype=torch.bfloat16, device="cuda") for s in sizes)
        got = pack_merged_dys_padded(dys, sizes, m, rows)
        ref = torch.zeros((rows, sum(sizes)), dtype=torch.bfloat16, device="cuda")
        ref[:m] = torch.cat(dys, dim=-1)
        assert torch.equal(got, ref)


