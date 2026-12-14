"""Dense MXFP4 KV cache for ATOM rollout on standard (non-sparse) GQA models.

ATOM ships an MXFP4 (``--kv-cache-dtype fp4``) KV cache only for MiniMax-M3.1's
block-sparse attention: the pages, the writer and the ``pa_decode`` reader all
exist, but the read is wrapped by ``sparse_pa_mxfp4`` which only attends the
``topk`` pages an indexer selects. A dense GQA model (Qwen3) has no indexer, so
this module drives the same MXFP4 page kernels densely -- every query row
attends *all* of its pages -- which is ordinary full attention over an MXFP4 KV
cache.

Two primitives, both on the page layout of ``minimax_m3.mxfp4_pages``
(``[pages, Hkv, 8704]`` uint8, a 128-token page = 64 B e2m1 data + 4 B e8m0
scale per token per head):

* :func:`insert_kv` quantizes new K/V rows with ``dynamic_mxfp4_quant`` -- the
  exact op ATOM's writer uses, so the bytes match -- and scatters them into
  their page slots.
* :func:`dense_decode` / :func:`dense_prefill` build the "all pages" block table
  the sparse reader would get from a full selection and call ``sparse_pa_mxfp4``.

:func:`ref_attention` is a quantize/dequantize reference (same MXFP4 rounding,
plain SDPA) for bit-for-bit-free numerical checks.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# Page geometry mirrors atom.model_ops.minimax_m3.mxfp4_pages / geometry.
PAGE = 128          # SPARSE_BLOCK_SIZE: tokens per page
HEAD_DIM = 128
DATA_BYTES = HEAD_DIM // 2    # 64: two e2m1 per byte
SCALE_BYTES = HEAD_DIM // 32  # 4: one e8m0 per 32 elements
PAGE_BYTES = PAGE * (DATA_BYTES + SCALE_BYTES)  # 8704


def _page_views(pages: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(data ``[P,128,64]``, scale ``[P,128,4]``) uint8 views of ``[P, 8704]``.

    Identical strided view to ``minimax_m3.mxfp4_pages.page_views`` so the bytes
    we scatter are the bytes ``pa_decode`` reads.
    """
    if pages.dtype != torch.uint8 or pages.shape[-1] != PAGE_BYTES or pages.stride(-1) != 1:
        raise ValueError(f"MXFP4 pages must be contiguous uint8 [..., {PAGE_BYTES}]")
    lead, strides = tuple(pages.shape[:-1]), tuple(pages.stride()[:-1])
    off = pages.storage_offset()
    data = pages.as_strided((*lead, PAGE, DATA_BYTES), (*strides, DATA_BYTES, 1), off)
    scale = pages.as_strided((*lead, PAGE, SCALE_BYTES), (*strides, SCALE_BYTES, 1),
                             off + PAGE * DATA_BYTES)
    return data, scale


def _quant_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[N, 128]`` bf16 -> packed ``[N, 64]`` uint8 + e8m0 scale ``[N, 4]`` uint8."""
    from aiter.ops.triton.quant import dynamic_mxfp4_quant

    p, s = dynamic_mxfp4_quant(x.reshape(-1, HEAD_DIM).contiguous(), scaling_mode="even")
    return p.view(torch.uint8), s.view(torch.uint8)


@torch.no_grad()
def insert_kv(
    k: torch.Tensor,            # [num_tokens, Hkv, 128] bf16 (post rope/norm)
    v: torch.Tensor,            # [num_tokens, Hkv, 128] bf16
    k_pages: torch.Tensor,      # [pages, Hkv, 8704] uint8
    v_pages: torch.Tensor,      # [pages, Hkv, 8704] uint8
    slot_mapping: torch.Tensor, # [num_tokens] int64: global slot = page*128 + offset
) -> None:
    """Quantize and scatter new K/V rows into their MXFP4 page slots."""
    nt, hkv, _ = k.shape
    pages = k_pages.shape[0]
    kd, ks = _page_views(k_pages.view(pages * hkv, PAGE_BYTES))  # [P*Hkv,128,64],[.,128,4]
    vd, vs = _page_views(v_pages.view(pages * hkv, PAGE_BYTES))
    page = (slot_mapping // PAGE).to(torch.int64)
    off = (slot_mapping % PAGE).to(torch.int64)
    head = torch.arange(hkv, device=k.device, dtype=torch.int64)
    row = (page[:, None] * hkv + head[None, :]).reshape(-1)   # [num_tokens*Hkv]
    slot = off[:, None].expand(nt, hkv).reshape(-1)
    for src, (dd, sd) in ((k, (kd, ks)), (v, (vd, vs))):
        p, s = _quant_rows(src)                 # [nt*Hkv, 64], [nt*Hkv, 4]
        dd[row, slot] = p
        sd[row, slot] = s


def _dense_block_table(block_table: torch.Tensor, seq_lens: torch.Tensor,
                       hkv: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Full (all-pages) selection in the sparse reader's layout.

    Returns ``sparse_bt`` ``[rows*Hkv, max_pages]`` int32 of ``page*Hkv+head`` and
    ``sparse_ctx`` ``[rows*Hkv]`` int32. Beyond a row's live pages the id is
    repeated (the kernel bounds reads by ``sparse_ctx``, so padding is never read).
    """
    rows, max_blocks = block_table.shape
    npages = ((seq_lens + PAGE - 1) // PAGE).to(torch.int64)       # [rows]
    head = torch.arange(hkv, device=block_table.device, dtype=torch.int32)
    bt = block_table.to(torch.int32)[:, None, :].expand(rows, hkv, max_blocks)
    ids = bt * hkv + head[None, :, None]                          # [rows,Hkv,max_blocks]
    # Clamp padding columns to the last live page so no stale/-1 id is dereferenced.
    last = (npages - 1).clamp(min=0).to(torch.int32)[:, None, None]
    col = torch.arange(max_blocks, device=block_table.device, dtype=torch.int32)
    live = col[None, None, :] < npages.to(torch.int32)[:, None, None]
    pick = torch.where(live, col[None, None, :], last)
    ids = torch.gather(ids, 2, pick.expand(rows, hkv, max_blocks).to(torch.int64))
    ctx = seq_lens.to(torch.int32)[:, None].expand(rows, hkv).reshape(-1)
    return ids.reshape(rows * hkv, max_blocks).contiguous(), ctx.contiguous()


@torch.no_grad()
def dense_decode(
    q: torch.Tensor,            # [num_seqs, num_heads, 128] bf16 (1 query token/seq)
    k_pages: torch.Tensor,      # [pages, Hkv, 8704] uint8
    v_pages: torch.Tensor,
    block_table: torch.Tensor,  # [num_seqs, max_blocks] int32 physical page ids
    seq_lens: torch.Tensor,     # [num_seqs] int32 context length (incl. current)
    num_kv_heads: int,
    scale: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Full attention of each sequence's query token over its whole MXFP4 KV."""
    from atom.model_ops.minimax_m3.sparse_attn_mxfp4 import sparse_pa_mxfp4

    sparse_bt, sparse_ctx = _dense_block_table(block_table, seq_lens, num_kv_heads)
    qf = q.to(torch.float8_e4m3fn).contiguous()
    return sparse_pa_mxfp4(qf, k_pages, v_pages, sparse_bt, sparse_ctx,
                           num_kv_heads, scale, q.dtype, planned=True, out=out)


@torch.no_grad()
def dense_prefill(
    q: torch.Tensor,            # [total_q, num_heads, 128] bf16
    k_pages: torch.Tensor,      # [pages, Hkv, 8704] uint8 (new tokens already inserted)
    v_pages: torch.Tensor,
    block_table: torch.Tensor,  # [num_seqs, max_blocks] int32
    query_start_loc: torch.Tensor,  # [num_seqs+1] int32 cu_seqlens of q
    context_lens: torch.Tensor, # [num_seqs] int32 prefix length before this chunk
    num_kv_heads: int,
    scale: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal full attention over the MXFP4 KV for a prefill chunk.

    Each query token attends tokens ``0..context_lens[s] + local_pos``; the
    per-row context length bounds ``pa_decode`` at token granularity, so the
    causal mask (incl. a mid-page tail) is exact without a mask tensor.
    """
    from atom.model_ops.minimax_m3.sparse_attn_mxfp4 import sparse_pa_mxfp4

    dev = q.device
    starts = query_start_loc.to(torch.int64)
    nseq = starts.numel() - 1
    counts = starts[1:] - starts[:-1]
    seq_of = torch.repeat_interleave(torch.arange(nseq, device=dev), counts)   # [total_q]
    local = torch.arange(q.shape[0], device=dev) - starts[seq_of]
    row_ctx = (context_lens.to(torch.int64)[seq_of] + local + 1).to(torch.int32)  # [total_q]
    # Per query row: its sequence's pages, clamped past its live length.
    bt = block_table[seq_of]                                      # [total_q, max_blocks]
    sparse_bt, sparse_ctx = _dense_block_table(bt, row_ctx, num_kv_heads)
    qf = q.to(torch.float8_e4m3fn).contiguous()
    return sparse_pa_mxfp4(qf, k_pages, v_pages, sparse_bt, sparse_ctx,
                           num_kv_heads, scale, q.dtype, planned=False, out=out)


@torch.no_grad()
def ref_attention(
    q: torch.Tensor,            # [S, H, 128] bf16
    k: torch.Tensor,            # [T, Hkv, 128] bf16
    v: torch.Tensor,            # [T, Hkv, 128] bf16
    scale: float,
    causal_offset: int | None = None,
) -> torch.Tensor:
    """QDQ reference: K/V rounded through MXFP4 exactly as the cache stores them,
    then plain GQA SDPA. ``causal_offset`` gives query ``i`` keys ``0..offset+i``."""
    def qdq(x):
        from aiter.ops.triton.quant import dynamic_mxfp4_quant
        from lumenrl.quantization.mxfp4 import dequantize
        p, s = dynamic_mxfp4_quant(x.reshape(-1, HEAD_DIM).contiguous(), scaling_mode="even")
        return dequantize(p.view(torch.uint8), s.view(torch.uint8)).view_as(x)

    kq, vq = qdq(k), qdq(v)
    s, h = q.shape[0], q.shape[1]
    t, hkv = k.shape[0], k.shape[1]
    g = h // hkv
    qh = q.float().view(s, hkv, g, HEAD_DIM)
    kh, vh = kq.float().view(t, hkv, HEAD_DIM), vq.float().view(t, hkv, HEAD_DIM)
    logits = torch.einsum("shgd,thd->shgt", qh, kh) * scale
    if causal_offset is not None:
        qi = torch.arange(s, device=q.device) + causal_offset
        mask = torch.arange(t, device=q.device)[None, :] > qi[:, None]
        logits = logits.masked_fill(mask[:, None, None, :], float("-inf"))
    p = logits.softmax(-1)
    o = torch.einsum("shgt,thd->shgd", p, vh)
    return o.reshape(s, h, HEAD_DIM).to(q.dtype)
