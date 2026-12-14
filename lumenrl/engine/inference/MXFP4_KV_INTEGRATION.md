# Dense MXFP4 KV cache — ATOM rollout integration

The reusable core (`mxfp4_kv.py`) is validated on gfx950 (18/18, >30 dB SNR vs a
quant/dequant SDPA reference, decode + causal prefill). What remains is wiring it
into ATOM's `AiterAttentionBackend` so a dense GQA model (Qwen3) allocates and
attends an MXFP4 KV cache. The exact hooks, all found in the image's ATOM:

## Why it works at all

`--kv-cache-dtype fp4` is gated to MiniMax-M3.1 / DeepSeek-V4.1 by
`config._check_fp4_kv` (config.py:2034), but the MXFP4 pages, the `pa_decode`
reader and the `dynamic_mxfp4_quant` writer are generic. The only model-specific
thing is the *sparse* top-k selection; a dense model attends all pages. The core
already does the dense read/write; integration is allocation + dispatch.

## Injection points (ATOM, patched from LumenRL like the overlay atom_patch)

1. **Guard** — `config._check_fp4_kv` (config.py:2040) raises for non-M3/-V41.
   Relax it when our rollout flag is on (`quantization.rollout.kv_cache == "mxfp4"`).

2. **KV pool layout** — `aiter_attention.py:427` builds the pool key from
   `module.impl.kv_layout`. The sparse impl sets `self.kv_layout = Mxfp4KvLayout()`
   at `attention_mha.py:1376`. Our dense impl must set the **same** attribute, and
   the generic binding at `aiter_attention.py:~620` (`pool.kv_views(row)`, no scale
   planes for an fp4 pool) then hands back `[pages, Hkv, 8704]` uint8 — no sparse
   branch needed.

3. **Attention impl** — `base_attention.py:1214` takes `impl_cls` from
   `attn_backend.get_impl_cls()`. Replace the Qwen3 layers' `.impl` with
   `DenseMXFP4PagedAttentionImpl` in `MXFP4ModelRunner._build_and_load_model`
   (before the engine's KV-cache profiling allocates pools, so `impl.kv_layout`
   is read as MXFP4).

## DenseMXFP4PagedAttentionImpl.forward (subclass of PagedAttentionImpl)

The dense bf16 forward (attention_mha.py:~330-520) fuses rope + KV write +
attention in one kernel (`fused_qk_rope_reshape_and_cache`), which only writes
bf16/fp8 pages. The MXFP4 forward must unfuse:

```
q, k, v = split(qkv)
q, k    = rope(q, k, positions)          # ATOM's standalone rope op
k = qk_norm(k); (q = qk_norm(q))         # if the model has qk-norm
insert_kv(k, v, k_cache, v_cache, attn_metadata.slot_mapping)   # core
if decode rows:
    out_dec = dense_decode(q_dec, k_cache, v_cache,
                           attn_metadata.block_table, attn_metadata.seq_lens,
                           num_kv_heads, scale)                  # core (planned)
if prefill rows:
    out_pre = dense_prefill(q_pre, k_cache, v_cache,
                            attn_metadata.block_table, attn_metadata.query_start_loc,
                            attn_metadata.context_lens, num_kv_heads, scale)  # core
```

Open items to resolve with the full engine on GPU (single-GPU rollout, TP=1):
- exact `attn_metadata` field names + the decode/prefill row split ATOM uses;
- the standalone rope / qk-norm ops (reuse the model's `rotary_emb`, `q_norm`,
  `k_norm` as the sparse impl's `rope_cache` does);
- CUDA-graph capture of the decode path (the planned `pa_decode` is already the
  sparse decode's graph path, so the plan cache / fixed row counts should carry
  over — verify capture + replay);
- query dtype: the MXFP4 reader needs an e4m3 query (core casts it); confirm no
  accuracy loss vs keeping q in bf16 for the logits (M3 casts q to e4m3 too).

## Validation ladder

1. ✅ core kernels vs QDQ reference (`tests/unit/engine/test_mxfp4_kv.py`).
2. single-layer forward: dense MXFP4 impl vs the bf16 impl on one captured decode
   + one prefill (SNR, same harness).
3. full rollout: `kv_cache=mxfp4` generation vs bf16 KV on the 128 DAPO prompts —
   this is the accuracy number the task asks for.
4. RL step: a few steps with MXFP4 KV, check reward/KL match bf16-KV.
