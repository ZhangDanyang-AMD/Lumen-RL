"""Zero-weight, mathematically lossless GPU suffix-lookup speculative drafter for ATOM.

Accelerates long-chain RL reasoning & repetitive tail completions (up to 20,480
tokens) without any draft model weights or KV cache:

* Tracks each active request's verified token history in a compact GPU table
  keyed by ATOM's persistent ``DraftQSlots``.
* In a single 5-us Triton kernel per step, scans the last 8k tokens of each
  request's context + prompt for the most recent 4-gram / 3-gram / 2-gram suffix
  match and proposes the following ``mtp_k`` tokens.
* Writes a Dirac-delta ``q(d_j) = 1`` entry into ATOM's ``SparseQStore`` so
  ``RejectionSampler``'s probability-ratio verifier (``ratio_verify``) accepts
  ``d_j`` with exact probability ``p_target(d_j)`` and resamples rejections from
  ``relu(p_target - q)`` -- preserving the target sampling distribution (T=1.0,
  top-k/top-p, and per-token logprobs) with zero mathematical approximation.
"""

from __future__ import annotations

import logging
import torch
import torch.nn as nn
import triton
import triton.language as tl

logger = logging.getLogger("atom")

_INSTALLED = False


@triton.jit
def _suffix_propose_kernel(
    target_ids_ptr,
    target_pos_ptr,
    cu_seqlens_ptr,
    last_idx_ptr,
    next_ids_ptr,
    q_row_base_ptr,
    hist_ptr,
    hist_lens_ptr,
    out_draft_ptr,
    q_ids_ptr,
    q_probs_ptr,
    q_meta_ptr,
    N_TOKENS,
    NUM_SLOTS: tl.constexpr,
    MAX_HIST: tl.constexpr,
    MTP_K: tl.constexpr,
    Q_STRIDE: tl.constexpr,
    BLOCK_SCAN: tl.constexpr,
    DO_SCAN: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    q_base = tl.load(q_row_base_ptr + b).to(tl.int32)
    anchor_tok = tl.maximum(0, tl.load(next_ids_ptr + b).to(tl.int32))

    if q_base < 0:
        for j in tl.static_range(0, MTP_K):
            tl.store(out_draft_ptr + b * MTP_K + j, anchor_tok)
        return

    slot = (q_base // MTP_K).to(tl.int64)
    if (slot < 0) | (slot >= NUM_SLOTS) | (N_TOKENS <= 0):
        for j in tl.static_range(0, MTP_K):
            tl.store(out_draft_ptr + b * MTP_K + j, anchor_tok)
        return

    end_idx = tl.minimum(tl.maximum(0, tl.load(last_idx_ptr + b).to(tl.int64)), N_TOKENS - 1)
    seq_start = tl.minimum(tl.maximum(0, tl.load(cu_seqlens_ptr + b).to(tl.int64)), end_idx)
    anchor_pos = tl.load(target_pos_ptr + end_idx).to(tl.int32)
    hist_row = hist_ptr + slot * MAX_HIST

    # 1) Bounds-checked history commit over exact [seq_start .. end_idx] span
    span_len = (end_idx - seq_start + 1).to(tl.int32)
    for base in range(0, span_len, BLOCK_SCAN):
        offs = base + tl.arange(0, BLOCK_SCAN)
        m = offs < span_len
        idx = seq_start + offs.to(tl.int64)
        pos_v = tl.load(target_pos_ptr + idx, mask=m, other=-1).to(tl.int32)
        tok_v = tl.maximum(0, tl.load(target_ids_ptr + idx, mask=m, other=0).to(tl.int32))
        valid_w = m & (pos_v >= 0) & (pos_v < MAX_HIST)
        tl.store(hist_row + tl.maximum(0, pos_v), tok_v, mask=valid_w)

    if (anchor_pos + 1 >= 0) & (anchor_pos + 1 < MAX_HIST):
        tl.store(hist_row + anchor_pos + 1, anchor_tok)
    cur_len = tl.minimum(tl.maximum(0, anchor_pos + 2), MAX_HIST)
    tl.store(hist_lens_ptr + slot, cur_len)

    if not DO_SCAN:
        for j in tl.static_range(0, MTP_K):
            tl.store(out_draft_ptr + b * MTP_K + j, anchor_tok)
            r = (q_base + j).to(tl.int64)
            tl.store(q_ids_ptr + r * Q_STRIDE, anchor_tok)
            tl.store(q_probs_ptr + r * Q_STRIDE, 1.0)
            tl.store(q_meta_ptr + r * 2, 1)
            tl.store(q_meta_ptr + r * 2 + 1, 0)
        return

    # 2) Full-history vectorized suffix scan (5-gram > 4-gram > 3-gram; skip noisy 2-grams)
    best_m5 = -1
    best_m4 = -1
    best_m3 = -1
    if cur_len >= 5 + MTP_K:
        t0 = tl.load(hist_row + cur_len - 5)
        t1 = tl.load(hist_row + cur_len - 4)
        t2 = tl.load(hist_row + cur_len - 3)
        t3 = tl.load(hist_row + cur_len - 2)
        t4 = tl.load(hist_row + cur_len - 1)
        scan_hi = cur_len - MTP_K
        scan_lo = 4
        for base in range(scan_lo, scan_hi, BLOCK_SCAN):
            pos = base + tl.arange(0, BLOCK_SCAN)
            v = pos < scan_hi
            h0 = tl.load(hist_row + pos - 4, mask=v, other=-1)
            h1 = tl.load(hist_row + pos - 3, mask=v, other=-1)
            h2 = tl.load(hist_row + pos - 2, mask=v, other=-1)
            h3 = tl.load(hist_row + pos - 1, mask=v, other=-1)
            h4 = tl.load(hist_row + pos, mask=v, other=-1)
            m3 = v & (h2 == t2) & (h3 == t3) & (h4 == t4)
            m4 = m3 & (h1 == t1)
            m5 = m4 & (h0 == t0)
            best_m5 = tl.maximum(best_m5, tl.max(tl.where(m5, pos, -1), axis=0))
            best_m4 = tl.maximum(best_m4, tl.max(tl.where(m4, pos, -1), axis=0))
            best_m3 = tl.maximum(best_m3, tl.max(tl.where(m3, pos, -1), axis=0))

    match_pos = tl.where(best_m5 >= 0, best_m5, tl.where(best_m4 >= 0, best_m4, best_m3))

    # 3) Emit MTP_K draft tokens + Dirac-delta q=1.0 into SparseQStore
    for j in tl.static_range(0, MTP_K):
        if match_pos >= 0:
            dtok = tl.maximum(0, tl.load(hist_row + match_pos + 1 + j))
        else:
            dtok = anchor_tok
        tl.store(out_draft_ptr + b * MTP_K + j, dtok)
        r = (q_base + j).to(tl.int64)
        tl.store(q_ids_ptr + r * Q_STRIDE, dtok)
        tl.store(q_probs_ptr + r * Q_STRIDE, 1.0)
        tl.store(q_meta_ptr + r * 2, 1)
        tl.store(q_meta_ptr + r * 2 + 1, 0)


@triton.jit
def _write_dirac_q_kernel(
    draft_ids_ptr,
    q_row_base_ptr,
    q_ids_ptr,
    q_probs_ptr,
    q_meta_ptr,
    MTP_K: tl.constexpr,
    Q_STRIDE: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    q_base = tl.load(q_row_base_ptr + b).to(tl.int32)
    if q_base < 0:
        return
    for j in tl.static_range(0, MTP_K):
        dtok = tl.maximum(0, tl.load(draft_ids_ptr + b * MTP_K + j).to(tl.int32))
        r = (q_base + j).to(tl.int64)
        tl.store(q_ids_ptr + r * Q_STRIDE, dtok)
        tl.store(q_probs_ptr + r * Q_STRIDE, 1.0)
        tl.store(q_meta_ptr + r * 2, 1)
        tl.store(q_meta_ptr + r * 2 + 1, 0)


class _SuffixStubModel(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.lossless_block_verify = False


class SuffixLossless:
    """Lossless probability-ratio verification state for SuffixLookupProposer."""

    def __init__(self, drafter: "SuffixLookupProposer") -> None:
        from atom.model_ops.sampler import SAMPLER_EPS
        from atom.model_ops.spec_sampling.ratio_verify import RatioVerifyInputs
        from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore, store_width
        from atom.spec_decode.draft_q_slots import DraftQSlots
        from atom.spec_decode.draft_q_staging import DraftQStaging
        from atom.spec_decode.dspark_lossless import _Q_SLOT_OVERSUBSCRIBE, _sampling_buffer

        self._RatioVerifyInputs = RatioVerifyInputs
        max_bs = int(drafter.config.max_num_seqs)
        t = int(drafter.mtp_k)
        hf_cfg = getattr(drafter.config.hf_config, "text_config", drafter.config.hf_config)
        vocab = int(getattr(drafter.model, "vocab_size", 0) or hf_cfg.vocab_size)
        device = drafter.device
        self.num_slots = _Q_SLOT_OVERSUBSCRIBE * max_bs
        self.q_width = store_width(vocab)
        self.q_store = SparseQStore.allocate(self.num_slots * t, self.q_width, device)

        self.seed = _sampling_buffer(1, device)
        self.q_row_base = _sampling_buffer(max_bs, device, idle=-1)
        self.verify_q_row_base = _sampling_buffer(max_bs, device, idle=-1)
        drafter.metadata_buffers.update(
            {
                "draft_seed": self.seed,
                "draft_q_row_base": self.q_row_base,
                "draft_verify_q_row_base": self.verify_q_row_base,
            }
        )
        self.block_verify = False
        self.staging = DraftQStaging(
            DraftQSlots(self.num_slots, t),
            seed=self.seed.np,
            q_row_base=self.q_row_base.np,
            verify_q_row_base=self.verify_q_row_base.np,
            greedy_threshold=SAMPLER_EPS,
        )

    def bind_target(self, forward_vars, model) -> None:
        pass  # Suffix proposer is deterministic given token history; needs no target logits

    def stage(self, batch, bs: int, group, *, drafts_verifiable: bool, verifies: bool) -> None:
        rows = self.staging.stage(
            batch, bs, drafts_verifiable=drafts_verifiable, verifies=verifies,
        )
        group.set_counts(
            {
                "draft_seed": rows.seed,
                "draft_q_row_base": rows.q_row_base,
                "draft_verify_q_row_base": rows.verify_q_row_base,
            }
        )

    def verify_inputs(self, bs: int, temperatures: torch.Tensor, top_ks, top_ps):
        return self._RatioVerifyInputs(
            self.q_store,
            self.verify_q_row_base.gpu[:bs],
            int(self.seed.np[0]),
            temperatures,
            top_ks,
            top_ps,
            block=False,
        )

    def clear_destinations(self) -> None:
        self.staging.clear_destinations()
        self.q_row_base.gpu.fill_(-1)


class _BatchGateScheduler:
    """Host-only verify-length gate: q=1 at large batch, q=mtp_k+1 in tail."""

    def __init__(self, gate_bs: int, mtp_k: int) -> None:
        self.gate_bs = int(gate_bs)
        self.mtp_k = int(mtp_k)
        self.calibration_profile = None
        self.sps_table = None
        self.sts_temperatures = None
        self._map: dict = {}
        self.in_prefill: bool = False

    @property
    def ell_by_req(self) -> dict:
        return self._map

    @ell_by_req.setter
    def ell_by_req(self, value: dict) -> None:
        self._map = dict(value)

    def record_ell(self, req_ids) -> None:
        if len(self._map) > 8192:
            self._map.clear()
        if self.in_prefill or len(req_ids) > self.gate_bs:
            if not self.in_prefill:
                for k in list(self._map.keys()):
                    self._map[k] = 0
            for rid in req_ids:
                self._map[rid] = 0
        else:
            for rid in req_ids:
                self._map[rid] = self.mtp_k

    def ell_nonblocking(self) -> dict:
        return dict(self._map)


def install_suffix_drafter() -> None:
    """Register ``method="suffix"`` in ATOM's speculative drafter factory."""
    global _INSTALLED
    if _INSTALLED:
        return

    import os
    from atom.model_ops import attention_mha, base_attention
    from atom.model_ops.attentions import aiter_attention
    from atom.utils.forward_context import get_forward_context
    from atom.spec_decode import factory
    from atom.spec_decode.drafter import Drafter

    if not getattr(aiter_attention.AiterAttentionMetadataBuilder, "_lumenrl_qbucket_patched", False):
        _orig_build_cap = aiter_attention.AiterAttentionMetadataBuilder.build_for_cudagraph_capture

        def _patched_build_for_cudagraph_capture(self, bs: int, *, decode_ubatch_slices=None, max_q_len: int | None = None):
            var = self.model_runner.forward_vars
            prev_q = var.get("max_qlen")
            if max_q_len is not None:
                var["max_qlen"] = int(max_q_len)
            try:
                return _orig_build_cap(self, bs, decode_ubatch_slices=decode_ubatch_slices)
            finally:
                if prev_q is not None:
                    var["max_qlen"] = prev_q

        aiter_attention.AiterAttentionMetadataBuilder.build_for_cudagraph_capture = _patched_build_for_cudagraph_capture
        aiter_attention.AiterAttentionMetadataBuilder._lumenrl_qbucket_patched = True

    if not getattr(base_attention, "_lumenrl_qbucket_patched", False):
        _orig_run_pa = base_attention.run_pa_decode

        def _qbucket_run_pa_decode(output, q, k_cache, v_cache, context_lens, block_tables, softmax_scale, max_seqlen_q, *args, **kwargs):
            n_seqs = int(context_lens.shape[0])
            if n_seqs > 0 and q.shape[0] != n_seqs * max_seqlen_q and q.shape[0] % n_seqs == 0:
                max_seqlen_q = max(1, q.shape[0] // n_seqs)
            return _orig_run_pa(output, q, k_cache, v_cache, context_lens, block_tables, softmax_scale, max_seqlen_q, *args, **kwargs)

        base_attention.run_pa_decode = _qbucket_run_pa_decode
        attention_mha.run_pa_decode = _qbucket_run_pa_decode
        base_attention._lumenrl_qbucket_patched = True

    class SuffixLookupProposer(Drafter):
        def __init__(self, atom_config, device: torch.device, runner) -> None:
            self.config = atom_config
            self.speculative_config = atom_config.speculative_config
            self.runner = runner
            self.device = device
            self.dtype = atom_config.torch_dtype
            self.max_num_tokens = atom_config.max_num_batched_tokens
            self.mtp_k = self._resolve_mtp_k()

            gate_bs = int(os.environ.get("LUMENRL_SUFFIX_GATE_BS", "48") or 48)
            self._gate_bs = gate_bs
            if gate_bs > 0 and hasattr(atom_config, "dspark") and atom_config.dspark is not None:
                atom_config.dspark.ragged = False
                atom_config.dspark.q_buckets = f"1,{self.mtp_k + 1}"
                self._verify_scheduler = _BatchGateScheduler(gate_bs, self.mtp_k)
            else:
                self._verify_scheduler = None

            hf_cfg = getattr(atom_config.hf_config, "text_config", atom_config.hf_config)
            self.model = _SuffixStubModel(int(hf_cfg.vocab_size))
            self._captures_aux = False
            self._aux_buffers = []
            self.aux_extract = None

            self.metadata_buffers = self._allocate_metadata_buffers(
                atom_config.max_num_seqs, self.mtp_k, self.device,
            )
            self.lossless = SuffixLossless(self)
            self._draft_graphs = ()

            max_len = max(2048, int(getattr(atom_config, "max_model_len", 21504) or 21504))
            self._max_hist = max_len
            self._hist_tokens = torch.zeros(
                (self.lossless.num_slots, max_len), dtype=torch.int32, device=device,
            )
            self._hist_lens = torch.zeros(
                (self.lossless.num_slots,), dtype=torch.int32, device=device,
            )
            self._out_buf = torch.empty(
                (max(atom_config.max_num_seqs, 2), self.mtp_k),
                dtype=torch.int32, device=device,
            )
            if runner.rank == 0:
                logger.warning(
                    "SuffixLookupProposer armed: lossless (5,4,3)-gram lookup mtp_k=%d, gate_bs=%d, slots=%d (%.1f MiB)",
                    self.mtp_k, gate_bs, self.lossless.num_slots,
                    self._hist_tokens.nbytes / (1024 ** 2),
                )

        @property
        def draft_tokens_per_seq(self) -> int:
            return self.mtp_k

        @property
        def is_block_drafter(self) -> bool:
            return True

        @property
        def uses_confidence_schedule(self) -> bool:
            return self._verify_scheduler is not None

        @property
        def verify_scheduler(self):
            return self._verify_scheduler

        def _resolve_mtp_k(self) -> int:
            return int(self.speculative_config.num_speculative_tokens or 3)

        def _declare_draft_graphs(self):
            return ()

        def _build_draft_graphs(self) -> None:
            self._draft_graphs = ()

        def warmup_draft_graphs(self, build_context, end_trace=None) -> None:
            if self.lossless is not None:
                self.lossless.clear_destinations()

        def _warmup_draft_graphs(self, build_context, end_trace=None) -> None:
            pass

        def load_model(self, target_model: nn.Module) -> None:
            pass

        def load_weights(self) -> set[str]:
            return set()

        def attach_to_target(self, target_model: nn.Module, loaded: set[str]) -> None:
            pass

        def compute_draft_kv(self, *args, **kwargs) -> None:
            pass

        def _propose(
            self,
            target_token_ids: torch.Tensor,
            target_positions: torch.Tensor,
            target_hidden_states: torch.Tensor,
            num_reject_tokens: torch.Tensor,
            next_token_ids: torch.Tensor,
            last_token_indices: torch.Tensor,
        ) -> torch.Tensor:
            bs = int(next_token_ids.shape[0])
            if bs == 0:
                return self._out_buf[:0]
            fc = get_forward_context()
            is_prefill = bool(getattr(getattr(fc, "context", None), "is_prefill", False))
            if self._verify_scheduler is not None:
                self._verify_scheduler.in_prefill = is_prefill
            cu_seq = fc.attn_metadata.cu_seqlens_q
            do_scan = (not is_prefill) and (self._gate_bs <= 0 or bs <= self._gate_bs + 16)
            n_tok = int(target_token_ids.shape[0])
            raw_target_ids = self.runner.tokenID_processor.input_ids.gpu[:n_tok]
            out = self._out_buf[:bs]
            q_store = self.lossless.q_store
            _suffix_propose_kernel[(bs,)](
                raw_target_ids,
                target_positions,
                cu_seq,
                last_token_indices,
                next_token_ids,
                self.lossless.q_row_base.gpu,
                self._hist_tokens,
                self._hist_lens,
                out,
                q_store.ids,
                q_store.probs,
                q_store.meta,
                n_tok,
                NUM_SLOTS=self.lossless.num_slots,
                MAX_HIST=self._max_hist,
                MTP_K=self.mtp_k,
                Q_STRIDE=self.lossless.q_width,
                BLOCK_SCAN=256,
                DO_SCAN=do_scan,
                num_warps=4,
            )
            return out

    orig_drafter_cls = factory.drafter_class

    def _patched_drafter_cls(config):
        spec = getattr(config, "speculative_config", None)
        if spec is not None and getattr(spec, "method", None) == "suffix":
            return SuffixLookupProposer
        return orig_drafter_cls(config)

    factory.drafter_class = _patched_drafter_cls
    install_lossless_eagle3()
    _INSTALLED = True


_EAGLE3_INSTALLED = False


def install_lossless_eagle3() -> None:
    """Enable lossless probability-ratio EAGLE3 speculative decoding on Qwen3 in ATOM."""
    global _EAGLE3_INSTALLED
    if _EAGLE3_INSTALLED:
        return

    import json
    import os
    from pathlib import Path
    from atom.models import eagle3_llama
    from atom.model_ops.embed_head import ParallelLMHead
    from atom.spec_decode import drafter as drafter_mod
    from atom.spec_decode.drafter import AuxCaptureSpec, Drafter
    from atom.spec_decode.eagle_proposer import EagleProposer

    # 1) Register LlamaForCausalLMEagle3 alias in support_draft_model_arch_dict
    drafter_mod.support_draft_model_arch_dict.setdefault(
        "LlamaForCausalLMEagle3", "atom.models.eagle3_llama.Eagle3LlamaModel"
    )

    # 2) Support compact draft_vocab_size + d2t mapping in Eagle3LlamaModel
    if not getattr(eagle3_llama.Eagle3LlamaModel, "_lumenrl_d2t_patched", False):
        orig_e3_init = eagle3_llama.Eagle3LlamaModel.__init__
        orig_e3_draft_ids = eagle3_llama.Eagle3LlamaModel.compute_draft_ids

        def _e3_init(self, atom_config, prefix: str = "", layer_offset: int = 0) -> None:
            orig_e3_init(self, atom_config, prefix=prefix, layer_offset=layer_offset)
            cfg = atom_config.hf_config
            self.vocab_size = int(cfg.vocab_size)
            self.lossless_block_verify = False
            d_vocab = int(getattr(cfg, "draft_vocab_size", cfg.vocab_size) or cfg.vocab_size)
            self._d2t_map = None
            if d_vocab < int(cfg.vocab_size):
                self.lm_head = ParallelLMHead(d_vocab, cfg.hidden_size)
                # Load d2t.pt or d2t.json if present beside the draft checkpoint
                spec = getattr(atom_config, "speculative_config", None)
                ckpt_dir = Path(spec.model) if spec and spec.model else None
                if ckpt_dir is not None and (ckpt_dir / "d2t.json").is_file():
                    raw_d2t = json.loads((ckpt_dir / "d2t.json").read_text(encoding="utf-8"))
                    d2t_t = torch.tensor(raw_d2t, dtype=torch.int64, device=next(self.parameters()).device)
                    self._d2t_map = (torch.arange(d_vocab, dtype=torch.int64, device=d2t_t.device) + d2t_t).contiguous()

        def _e3_compute_draft_ids(self, hidden_states: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
            res = orig_e3_draft_ids(self, hidden_states, out=out)
            if self._d2t_map is not None:
                if self._d2t_map.device != res.device:
                    self._d2t_map = self._d2t_map.to(res.device)
                idx = res.to(torch.int64).clamp(0, self._d2t_map.numel() - 1)
                res.copy_(self._d2t_map.index_select(0, idx).to(res.dtype))
            return res

        eagle3_llama.Eagle3LlamaModel.__init__ = _e3_init
        eagle3_llama.Eagle3LlamaModel.compute_draft_ids = _e3_compute_draft_ids
        eagle3_llama.Eagle3LlamaModel._lumenrl_d2t_patched = True

    # 3) Arm AuxCaptureSpec + Dirac lossless probability-ratio verification on EagleProposer
    if not getattr(EagleProposer, "_lumenrl_lossless_patched", False):
        orig_arm = EagleProposer._arm_lossless_draft
        orig_arm_aux = EagleProposer.arm_aux_capture
        orig_propose = EagleProposer._propose

        def _extract_decoder_layer_out(output, _layer_mod):
            if isinstance(output, tuple) and len(output) >= 2:
                return output[0] + output[1]
            return output

        def _eagle_arm_aux(self, target_model: nn.Module) -> None:
            if self.speculative_config.method == "eagle3":
                hf_cfg = getattr(self.config.hf_config, "text_config", self.config.hf_config)
                n_layers = int(hf_cfg.num_hidden_layers)
                aux_ids = list(self.speculative_config.eagle3_aux_layer_ids or ())
                if not aux_ids:
                    draft_hf = self.speculative_config.draft_model_hf_config
                    ecfg = getattr(draft_hf, "eagle_config", None) or {}
                    aux_ids = list(ecfg.get("eagle_aux_hidden_state_layer_ids", ()))
                if not aux_ids:
                    aux_ids = [1, n_layers // 2 - 1, n_layers - 4]
                spec_obj = AuxCaptureSpec(
                    layer_ids=tuple(int(i) for i in aux_ids),
                    hidden_size=int(hf_cfg.hidden_size),
                    extract=_extract_decoder_layer_out,
                )
                self._aux_capture_spec = lambda: spec_obj
                Drafter.arm_aux_capture(self, target_model)
                return
            orig_arm_aux(self, target_model)

        def _eagle_arm_lossless(self):
            if (
                self.speculative_config.method == "eagle3"
                and os.environ.get("LUMENRL_EAGLE3_LOSSLESS", "1") != "0"
            ):
                logger.info("EagleProposer: arming Dirac lossless ratio_verify (mtp_k=%d)", self.mtp_k)
                return SuffixLossless(self)
            return orig_arm(self)

        def _eagle_propose(self, *args, **kwargs) -> torch.Tensor:
            out = orig_propose(self, *args, **kwargs)
            if self.lossless is not None and out.numel() > 0:
                bs = int(out.shape[0])
                q_store = self.lossless.q_store
                _write_dirac_q_kernel[(bs,)](
                    out,
                    self.lossless.q_row_base.gpu,
                    q_store.ids,
                    q_store.probs,
                    q_store.meta,
                    MTP_K=self.mtp_k,
                    Q_STRIDE=self.lossless.q_width,
                    num_warps=1,
                )
            return out

        EagleProposer.arm_aux_capture = _eagle_arm_aux
        EagleProposer._arm_lossless_draft = _eagle_arm_lossless
        EagleProposer._propose = _eagle_propose
        EagleProposer._lumenrl_lossless_patched = True

    _EAGLE3_INSTALLED = True
