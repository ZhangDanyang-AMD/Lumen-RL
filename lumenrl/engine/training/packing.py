"""Sequence packing for efficient training with AITER flash_attn_varlen_func.

Eliminates padding waste by concatenating actual tokens from multiple sequences
into a single flat tensor and using variable-length flash attention to maintain
correct cross-sequence isolation.

Usage in training step::

    packed = pack_sequences(input_ids, attention_mask)
    with PackingContext(packed.cu_seqlens, packed.max_seqlen):
        outputs = model(input_ids=packed.input_ids,
                        position_ids=packed.position_ids,
                        attention_mask=None)
        logits = outputs.logits.squeeze(0)
        flat_lp = packed_token_log_probs(logits, packed.input_ids.squeeze(0),
                                         packed.cu_seqlens)
        log_probs = unpack_log_probs(flat_lp, packed.cu_seqlens,
                                      packed.seq_lens, input_ids.shape[1])
"""

from __future__ import annotations

import logging
from typing import NamedTuple, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _online_ce_entropy_fwd_kernel(
    logits_ptr, targets_ptr, neg_loss_ptr, lse_ptr, ent_ptr,
    stride_lm, V, scale,
    WANT_ENT: tl.constexpr, BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * stride_lm
    m_i = -float("inf")
    d_i = 0.0
    w_i = 0.0
    for off in range(0, V, BLOCK_V):
        cols = off + tl.arange(0, BLOCK_V)
        mask = cols < V
        z = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32) * scale
        blk_max = tl.max(z, axis=0)
        m_new = tl.maximum(m_i, blk_max)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(mask, tl.exp(z - m_new), 0.0)
        d_i = d_i * alpha + tl.sum(p, axis=0)
        if WANT_ENT:
            w_i = w_i * alpha + tl.sum(tl.where(mask, p * z, 0.0), axis=0)
        m_i = m_new
    lse = m_i + tl.log(d_i)
    tgt = tl.load(targets_ptr + row).to(tl.int64)
    z_tgt = tl.load(row_ptr + tgt).to(tl.float32) * scale
    tl.store(neg_loss_ptr + row, z_tgt - lse)
    tl.store(lse_ptr + row, lse)
    if WANT_ENT:
        tl.store(ent_ptr + row, lse - (w_i / d_i))


@triton.jit
def _online_ce_inplace_bwd_kernel(
    logits_ptr, targets_ptr, lse_ptr, grad_neg_loss_ptr,
    stride_lm, V, scale, BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    g_neg = tl.load(grad_neg_loss_ptr + row).to(tl.float32)
    row_ptr = logits_ptr + row * stride_lm
    if g_neg == 0.0:
        for off in range(0, V, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            tl.store(row_ptr + cols, tl.zeros([BLOCK_V], dtype=logits_ptr.dtype.element_ty), mask=cols < V)
        return
    # d(-neg_loss)/d(logits) * (-g_neg) = (-g_neg * scale) * (softmax(z) - 1_{v==tgt})
    g = -g_neg * scale
    lse = tl.load(lse_ptr + row).to(tl.float32)
    tgt = tl.load(targets_ptr + row).to(tl.int64)
    for off in range(0, V, BLOCK_V):
        cols = off + tl.arange(0, BLOCK_V)
        mask = cols < V
        z = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32) * scale
        prob = tl.exp(z - lse)
        ind = tl.where(cols == tgt, 1.0, 0.0)
        dl = (g * (prob - ind)).to(logits_ptr.dtype.element_ty)
        tl.store(row_ptr + cols, dl, mask=mask)

# Flash-Attention's Triton cross-entropy, the same kernel verl reaches through
# `logprobs_from_logits`. It fuses log_softmax + gather and supports an in-place
# backward, so per-token log-probs cost no extra vocab-sized allocation.
try:
    from flash_attn.ops.triton.cross_entropy import cross_entropy_loss as _FUSED_CROSS_ENTROPY
except ImportError:  # fall back to chunked log_softmax + gather
    _FUSED_CROSS_ENTROPY = None

# ---------------------------------------------------------------------------
# Packing context (module-global, survives gradient checkpointing recompute)
# ---------------------------------------------------------------------------
# PyTorch's non-reentrant gradient checkpointing (use_reentrant=False)
# recomputes forward in a context where threading.local() state is NOT
# visible.  We use plain module globals instead — safe because training
# is single-threaded per process (FSDP2 uses one process per GPU).

_cu_seqlens: torch.Tensor | None = None
_max_seqlen: int = 0
_lm_head_spec: tuple[torch.Tensor, float, bool] | None = None
_lm_head_last_entropy: torch.Tensor | None = None


def consume_packed_lm_head_entropy() -> torch.Tensor | None:
    """Pop the shifted 1-D entropy tensor computed alongside chunked lm_head log-probs."""
    global _lm_head_last_entropy
    ent = _lm_head_last_entropy
    _lm_head_last_entropy = None
    return ent


def set_packing_context(
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    lm_head_spec: tuple[torch.Tensor, float, bool] | None = None,
) -> None:
    """Store packing metadata (used by attention & lm_head patches during forward)."""
    global _cu_seqlens, _max_seqlen, _lm_head_spec, _lm_head_last_entropy
    _cu_seqlens = cu_seqlens
    _max_seqlen = max_seqlen
    _lm_head_spec = lm_head_spec
    _lm_head_last_entropy = None


def get_packing_context() -> tuple[torch.Tensor, int] | None:
    """Return (cu_seqlens, max_seqlen) or None if not in a packed forward pass."""
    if _cu_seqlens is None:
        return None
    return _cu_seqlens, _max_seqlen


def clear_packing_context() -> None:
    global _cu_seqlens, _max_seqlen, _lm_head_spec, _lm_head_last_entropy
    _cu_seqlens = None
    _max_seqlen = 0
    _lm_head_spec = None
    _lm_head_last_entropy = None


class PackingContext:
    """Context manager that keeps packing metadata alive through backward.

    Must wrap both forward AND backward so that gradient checkpointing
    recomputation can see the packing state.
    """

    def __init__(
        self,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        *,
        packed_ids: torch.Tensor | None = None,
        temperature: float = 1.0,
        want_entropy: bool = False,
    ) -> None:
        self.cu_seqlens = cu_seqlens
        self.max_seqlen = max_seqlen
        self.lm_head_spec = (
            (packed_ids.squeeze(0) if packed_ids.dim() == 2 else packed_ids, float(temperature), bool(want_entropy))
            if packed_ids is not None
            else None
        )

    def __enter__(self) -> "PackingContext":
        set_packing_context(self.cu_seqlens, self.max_seqlen, self.lm_head_spec)
        return self

    def __exit__(self, *args: object) -> None:
        clear_packing_context()


# ---------------------------------------------------------------------------
# Pack / unpack utilities
# ---------------------------------------------------------------------------


class PackedBatch(NamedTuple):
    input_ids: torch.Tensor      # (1, total_tokens)
    position_ids: torch.Tensor   # (1, total_tokens)
    cu_seqlens: torch.Tensor     # (B+1,) int32
    seq_lens: torch.Tensor       # (B,) long
    max_seqlen: int


def pack_from_nested(
    input_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seq_lens: torch.Tensor,
) -> PackedBatch:
    """Create a :class:`PackedBatch` from pre-packed (remove-padding) tensors.

    Unlike :func:`pack_sequences` which takes padded ``(B, S)`` inputs,
    this accepts already-concatenated tokens (e.g. from nested tensors or
    an upstream packing pass).

    Args:
        input_ids: ``(1, total_tokens)`` or ``(total_tokens,)`` already-packed tokens.
        cu_seqlens: ``(B+1,)`` int32 cumulative sequence lengths.
        seq_lens: ``(B,)`` long per-sequence actual lengths.

    Returns:
        A :class:`PackedBatch` ready for model forward + ``PackingContext``.
    """
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    total_tokens = input_ids.shape[-1]
    device = input_ids.device
    max_seqlen = int(seq_lens.max().item())

    position_ids = torch.empty(total_tokens, dtype=torch.long, device=device)
    B = seq_lens.shape[0]
    for i in range(B):
        start = int(cu_seqlens[i].item())
        sl = int(seq_lens[i].item())
        position_ids[start:start + sl] = torch.arange(sl, device=device)

    return PackedBatch(
        input_ids=input_ids,
        position_ids=position_ids.unsqueeze(0),
        cu_seqlens=cu_seqlens,
        seq_lens=seq_lens,
        max_seqlen=max_seqlen,
    )


def pack_sequences(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    tp_align: int = 1,
) -> PackedBatch:
    """Pack left-padded sequences into a contiguous flat tensor.

    Args:
        input_ids: ``(B, S)`` left-padded token IDs.
        attention_mask: ``(B, S)`` where 1 = real token, 0 = pad.
        tp_align: Pad total_tokens to a multiple of this value (TP size)
            so that sequence-parallel reduce_scatter doesn't assert.

    Returns:
        A :class:`PackedBatch` with concatenated tokens, cumulative sequence
        lengths, per-sequence position IDs, and per-sequence actual lengths.
    """
    B, S = input_ids.shape
    device = input_ids.device

    mask_bool = attention_mask.bool()
    seq_lens = mask_bool.sum(dim=1).long()               # (B,)
    cu_seqlens = torch.zeros(B + 1, dtype=torch.int32, device=device)
    cu_seqlens[1:] = torch.cumsum(seq_lens.int(), dim=0)
    total_tokens = int(cu_seqlens[-1].item())
    max_seqlen = int(seq_lens.max().item()) if B > 0 else 0

    pad_len = (tp_align - total_tokens % tp_align) % tp_align
    real_ids = input_ids[mask_bool]
    pos_2d = mask_bool.long().cumsum(dim=1) - 1
    real_pos = pos_2d[mask_bool]
    if pad_len > 0:
        packed_ids = F.pad(real_ids, (0, pad_len), value=0)
        position_ids = F.pad(real_pos, (0, pad_len), value=0)
    else:
        packed_ids = real_ids
        position_ids = real_pos

    return PackedBatch(
        input_ids=packed_ids.unsqueeze(0),       # (1, total_padded)
        position_ids=position_ids.unsqueeze(0),  # (1, total_padded)
        cu_seqlens=cu_seqlens,
        seq_lens=seq_lens,
        max_seqlen=max_seqlen,
    )


def packed_token_log_probs(
    logits: torch.Tensor,
    packed_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute per-token log-probs from packed (flat) logits.

    Performs the shifted log_softmax + gather per sequence, vectorized.

    Args:
        logits: ``(total_padded, V)`` model output (may include TP-alignment
            padding beyond ``cu_seqlens[-1]``).
        packed_ids: ``(total_padded,)`` packed token IDs.
        cu_seqlens: ``(B+1,)`` cumulative sequence lengths.
        temperature: logits are divided by this before ``log_softmax``, matching
            verl's ``logits.div_(temperature)`` in ``_forward_micro_batch`` (so the
            training log-probs reflect the sampling distribution). Must be applied
            consistently to old/train/ref log-probs or the importance ratio drifts.

    Returns:
        Flat ``(total_real_tokens - B,)`` float32 tensor of shifted log-probs.
        Each sequence *i* contributes ``sl_i - 1`` values.
    """
    total_real = int(cu_seqlens[-1].item())
    logits = logits[:total_real]
    packed_ids = packed_ids[:total_real]
    total_tokens = total_real
    device = logits.device

    # not_last[j] = True if j is NOT the last token of any sequence
    not_last = torch.ones(total_tokens, dtype=torch.bool, device=device)
    not_last[cu_seqlens[1:].long() - 1] = False

    if _FUSED_CROSS_ENTROPY is not None and logits.is_cuda:
        # Fused path: one Triton kernel over the full (total_tokens, V) buffer,
        # with the backward writing dlogits in place. Never materializes a
        # log_softmax tensor, and the boundary rows are dropped *after* the
        # kernel so no second vocab-sized copy is made either. Their gradient is
        # zero because the selection below routes no upstream grad to them.
        targets = torch.empty_like(packed_ids)
        targets[:-1] = packed_ids[1:]
        targets[-1] = 0  # position is dropped by not_last
        losses, _ = _FUSED_CROSS_ENTROPY(
            logits if logits.is_contiguous() else logits.contiguous(),
            targets,
            logit_scale=(1.0 / temperature) if temperature != 1.0 else 1.0,
            inplace_backward=True,
        )
        return (-losses)[not_last].float()  # (total - B,)

    # Fallback: chunked log_softmax + gather. Needs the shifted copies.
    not_first = torch.ones(total_tokens, dtype=torch.bool, device=device)
    not_first[cu_seqlens[:-1].long()] = False
    shifted_logits = logits[not_last]                          # (total - B, V)
    shifted_targets = packed_ids[not_first].unsqueeze(-1)      # (total - B, 1)

    chunk_size = 4096
    lp_parts = []
    for start in range(0, shifted_logits.shape[0], chunk_size):
        end = min(start + chunk_size, shifted_logits.shape[0])
        z = shifted_logits[start:end]
        if temperature != 1.0:
            z = z / temperature
        row_lp = F.log_softmax(z, dim=-1)
        lp_parts.append(
            row_lp.gather(-1, shifted_targets[start:end]).squeeze(-1)
        )
    return torch.cat(lp_parts, dim=0).float()  # (total - B,)


@torch.no_grad()
def packed_token_entropy(
    logits: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_size: int = 1024,
    temperature: float = 1.0,
    upcast: bool = True,
) -> torch.Tensor:
    """Per-token predictive entropy for packed (flat) logits, shifted.

    Entropy at each non-last position ``H = logsumexp(z) - sum(softmax(z) * z)``,
    chunked to bound peak memory. Detached (metric only).

    Args:
        temperature: logits are divided by this before the entropy computation,
            matching verl's ``logits.div_(temperature)`` prior to
            ``entropy_from_logits`` (so the metric reflects the sampling
            distribution at the rollout temperature).
        upcast: if True (default) compute in float32; set False to compute in the
            logits' native dtype (e.g. bf16) to match verl's ``actor/entropy``,
            which is computed on the bf16 forward logits without upcasting.

    Returns a flat ``(total_tokens - B,)`` tensor aligned with
    :func:`packed_token_log_probs` output.
    """
    total_real = int(cu_seqlens[-1].item())
    logits = logits[:total_real]
    total_tokens = total_real
    device = logits.device
    not_last = torch.ones(total_tokens, dtype=torch.bool, device=device)
    not_last[cu_seqlens[1:].long() - 1] = False

    # Chunk over row slices (views) and drop the boundary rows afterwards, so no
    # vocab-sized copy of the logits is ever materialized.
    parts = []
    for start in range(0, total_tokens, chunk_size):
        end = min(start + chunk_size, total_tokens)
        z = logits[start:end]
        if upcast:
            z = z.float()
        if temperature != 1.0:
            z = z / temperature
        lse = torch.logsumexp(z, dim=-1)
        probs = torch.softmax(z, dim=-1)
        ent = lse - (probs * z).sum(dim=-1)
        parts.append(ent.float())
    if not parts:
        return torch.zeros(0, dtype=torch.float32, device=device)
    return torch.cat(parts, dim=0)[not_last]


def unpack_log_probs(
    flat_lp: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seq_lens: torch.Tensor,
    padded_seq_len: int,
) -> torch.Tensor:
    """Scatter packed log-probs back into left-padded ``[B, S-1]`` format.

    Args:
        flat_lp: ``(total_tokens - B,)`` from :func:`packed_token_log_probs`.
        cu_seqlens: ``(B+1,)`` cumulative sequence lengths.
        seq_lens: ``(B,)`` per-sequence actual lengths.
        padded_seq_len: ``S`` — the original padded sequence dimension.

    Returns:
        ``[B, S-1]`` tensor with log-probs placed at the correct positions
        for left-padded sequences.  Padding positions are zero.
    """
    B = seq_lens.shape[0]
    S_m1 = padded_seq_len - 1
    result = flat_lp.new_zeros(B, S_m1)
    if flat_lp.numel() == 0 or S_m1 <= 0:
        return result

    cols = torch.arange(S_m1, device=flat_lp.device).unsqueeze(0)
    starts = (S_m1 - (seq_lens - 1).clamp_min(0)).unsqueeze(1)
    result[cols >= starts] = flat_lp
    return result


class _ChunkedLMHeadCEFn(torch.autograd.Function):
    """Chunked ``F.linear(h, w, b)`` + single-pass Triton online-softmax CE & entropy
    with saved ``lse`` and in-place backward (~0.62 GB peak vs ~15 GB full [T, V])."""

    CHUNK = 2048

    @staticmethod
    def forward(
        ctx,
        h2d: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        logit_scale: float,
        want_entropy: bool,
    ) -> torch.Tensor:
        global _lm_head_last_entropy
        h_c_src = h2d.contiguous()
        T = h_c_src.shape[0]
        V = weight.shape[0]
        neg_losses = torch.empty(T, dtype=torch.float32, device=h2d.device)
        lse_all = torch.empty(T, dtype=torch.float32, device=h2d.device)
        ent_out = torch.empty(T, dtype=torch.float32, device=h2d.device) if want_entropy else neg_losses

        with torch.no_grad():
            logits_buf = torch.empty((min(T, _ChunkedLMHeadCEFn.CHUNK), V), dtype=weight.dtype, device=h2d.device)
            for s in range(0, T, _ChunkedLMHeadCEFn.CHUNK):
                e = min(s + _ChunkedLMHeadCEFn.CHUNK, T)
                n_rows = e - s
                logits_c = logits_buf[:n_rows]
                torch.matmul(h_c_src[s:e].to(weight.dtype), weight.t(), out=logits_c)
                if bias is not None:
                    logits_c.add_(bias)
                _online_ce_entropy_fwd_kernel[(n_rows,)](
                    logits_c, targets[s:e], neg_losses[s:e], lse_all[s:e], ent_out[s:e],
                    logits_c.stride(0), V, float(logit_scale),
                    WANT_ENT=want_entropy, BLOCK_V=4096, num_warps=8,
                )
            del logits_buf

        _lm_head_last_entropy = ent_out if want_entropy else None
        ctx.save_for_backward(h_c_src, weight, bias, targets, lse_all)
        ctx.logit_scale = float(logit_scale)
        return neg_losses

    @staticmethod
    def backward(ctx, grad_neg_losses: torch.Tensor):
        h_c_src, weight, bias, targets, lse_all = ctx.saved_tensors
        logit_scale = ctx.logit_scale
        T = h_c_src.shape[0]
        V = weight.shape[0]
        g_neg = grad_neg_losses.contiguous()

        needs_h = ctx.needs_input_grad[0]
        needs_w = ctx.needs_input_grad[1]
        needs_b = bias is not None and ctx.needs_input_grad[2]

        dh = torch.empty_like(h_c_src) if needs_h else None
        dw = torch.zeros_like(weight) if needs_w else None
        db = torch.zeros_like(bias) if needs_b else None

        with torch.no_grad():
            logits_buf = torch.empty((min(T, _ChunkedLMHeadCEFn.CHUNK), V), dtype=weight.dtype, device=h_c_src.device)
            for s in range(0, T, _ChunkedLMHeadCEFn.CHUNK):
                e = min(s + _ChunkedLMHeadCEFn.CHUNK, T)
                gl_c = g_neg[s:e]
                if not bool(gl_c.any()):
                    if dh is not None:
                        dh[s:e].zero_()
                    continue
                n_rows = e - s
                hc = h_c_src[s:e].to(weight.dtype)
                logits_c = logits_buf[:n_rows]
                torch.matmul(hc, weight.t(), out=logits_c)
                if bias is not None:
                    logits_c.add_(bias)
                # Overwrite logits_c in-place with dlogits (zero extra vocab buffer!)
                _online_ce_inplace_bwd_kernel[(n_rows,)](
                    logits_c, targets[s:e], lse_all[s:e], gl_c,
                    logits_c.stride(0), V, logit_scale,
                    BLOCK_V=4096, num_warps=8,
                )
                if dh is not None:
                    if dh.dtype == weight.dtype:
                        torch.matmul(logits_c, weight, out=dh[s:e])
                    else:
                        dh[s:e] = torch.matmul(logits_c, weight).to(dh.dtype)
                if dw is not None:
                    dw.addmm_(logits_c.t(), hc)
                if db is not None:
                    db.add_(logits_c.float().sum(dim=0).to(bias.dtype))
            del logits_buf

        return dh, dw, db, None, None, None


def patch_lm_head_for_packing(model: torch.nn.Module) -> bool:
    """Patch ``model.lm_head.forward`` so packed forwards with ``packed_ids`` compute
    shifted log-probs (and optional entropy) in 4k-token chunks without allocating ``[T, V]``."""
    from types import MethodType

    lm_head = getattr(model, "lm_head", None)
    if not isinstance(lm_head, torch.nn.Linear) or getattr(lm_head, "_lumenrl_chunked_patched", False):
        return False

    orig_forward = lm_head.forward

    def _chunked_lm_head_forward(self: torch.nn.Linear, hidden_states: torch.Tensor):
        if _cu_seqlens is None or _lm_head_spec is None:
            return orig_forward(hidden_states)
        packed_ids, temperature, want_entropy = _lm_head_spec
        total_real = int(_cu_seqlens[-1].item())
        h2d = hidden_states.reshape(-1, hidden_states.shape[-1])[:total_real]
        pids = packed_ids[:total_real]
        not_last = torch.ones(total_real, dtype=torch.bool, device=h2d.device)
        not_last[_cu_seqlens[1:].long() - 1] = False
        targets = torch.empty_like(pids)
        if total_real > 1:
            targets[:-1] = pids[1:]
        if total_real > 0:
            targets[-1] = 0
        logit_scale = (1.0 / temperature) if temperature != 1.0 else 1.0
        neg_losses = _ChunkedLMHeadCEFn.apply(
            h2d, self.weight, self.bias, targets, logit_scale, want_entropy,
        )
        global _lm_head_last_entropy
        if want_entropy and _lm_head_last_entropy is not None:
            _lm_head_last_entropy = _lm_head_last_entropy[not_last]
        else:
            _lm_head_last_entropy = None
        # Return a real 1-D Tensor so FSDP2's root post-forward hook attaches
        # its backward unshard/reduce-scatter hooks to ``CausalLMOutputWithPast.logits``.
        return neg_losses[not_last]

    lm_head.forward = MethodType(_chunked_lm_head_forward, lm_head)
    lm_head._lumenrl_chunked_patched = True
    return True


# ---------------------------------------------------------------------------
# Varlen attention patch
# ---------------------------------------------------------------------------

_original_attn_fn = None  # saved reference to the previous sdpa function


def _varlen_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> Tuple[torch.Tensor, None]:
    """AITER varlen flash attention wrapper for HF's attention interface.

    When a packing context is active, uses ``flash_attn_varlen_func`` with
    ``cu_seqlens`` for correct cross-sequence isolation.  Otherwise delegates
    to the original attention function (Lumen's ``flash_attn_func`` path).
    """
    ctx = get_packing_context()
    if ctx is None:
        # Not in a packed forward — use original attention path
        return _original_attn_fn(
            module, query, key, value, attention_mask,
            dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs,
        )

    cu_seqlens, max_seqlen = ctx

    from aiter import flash_attn_varlen_func

    # HF passes QKV as (B, H, S, D) where B=1 for packed input
    # Transpose to (B, S, H, D) then flatten to (total_tokens, H, D)
    B_dim, H_q, S_dim, D = query.shape
    H_k = key.shape[1]

    q = query.transpose(1, 2).reshape(-1, H_q, D)   # (total_tokens, H_q, D)
    k = key.transpose(1, 2).reshape(-1, H_k, D)     # (total_tokens, H_k, D)
    v = value.transpose(1, 2).reshape(-1, H_k, D)   # (total_tokens, H_k, D)

    softmax_scale = scaling if scaling is not None else D ** (-0.5)
    needs_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in [q, k, v]
    )

    result = flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_seqlen,
        max_seqlen_k=max_seqlen,
        dropout_p=dropout,
        softmax_scale=softmax_scale,
        causal=True,
        return_lse=needs_grad,
    )

    attn_output = result[0] if isinstance(result, tuple) else result
    # Reshape back to (B, S, H_q, D) for HF
    attn_output = attn_output.view(B_dim, S_dim, H_q, D).contiguous()
    return attn_output, None


def patch_attention_for_packing() -> bool:
    """Install varlen-aware attention as the HF ``sdpa`` backend.

    Must be called AFTER Lumen's ``patch_hf_sdpa()`` so that the original
    Lumen attention function is captured and used as the fallback.

    Returns True if the patch was applied, False otherwise.
    """
    global _original_attn_fn

    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except ImportError:
        logger.warning("Cannot import ALL_ATTENTION_FUNCTIONS; packing attention patch skipped.")
        return False

    # Save the current sdpa function (should be Lumen's _lumen_aiter_attention_forward)
    _original_attn_fn = ALL_ATTENTION_FUNCTIONS.get("sdpa")
    if _original_attn_fn is None:
        logger.warning("No 'sdpa' attention function registered; packing patch skipped.")
        return False

    ALL_ATTENTION_FUNCTIONS["sdpa"] = _varlen_attention_forward
    logger.info("Packing: HF sdpa attention patched -> varlen-aware (AITER flash_attn_varlen_func)")
    return True
