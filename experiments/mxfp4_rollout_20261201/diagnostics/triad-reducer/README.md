# MXFP4 A/B/C log-probability reducer

`reduce_triad.py` is a CPU-only, fail-closed reducer for the private FINAL3
MXFP4 sample. It consumes:

1. A's `mx-logprob-triad-schedule-v1` JSON, including the response IDs and A
   chosen-token log-probabilities;
2. B's `mx-logprob-triad-b1-receipt-v1` JSON and float32 `[response_tokens,
   sampler_support_width]` NPY full-logit matrix; and
3. C's `mx-logprob-triad-actor-c-private-v1` receipt with shifted response
   log-probabilities.

It verifies common checkpoint, runtime, tokenizer, mask, serving-config, token,
position, and tensor-shape identities before deriving B values. For each A
response token, B is computed with a stable full-support log-softmax of the
matching sampler-input logit row. C positions must equal the actor's documented
`[B, S-1]` shift for the same prompt-plus-response sequence. The reducer checks
the B NPY dtype, shape, byte count, response-step order, sampler support, and
receipt hash. It also checks C's actual full input/position hashes, output shape,
no-update flag, actor inventory, BF16 compute receipt, and AITER uint8 operand
receipts.

The public JSON contains only aggregate A-B, B-C, and A-C statistics, shared
identity hashes, and input artifact hashes. It does not copy token IDs, per-token
values, or full logits. Output creation is exclusive and mode `0600`.

Example:

```powershell
python reduce_triad.py `
  --schedule C:\private\triad\run\schedule.json `
  --b-receipt C:\private\triad\run\b\run\b.receipt.json `
  --b-logits C:\private\triad\run\b\run\b.sampler-input-logits.npy `
  --c-receipt C:\private\triad\run\actor-c.receipt.json `
  --output C:\private\triad\run\triad-aggregate.json
```

The reducer describes one prompt and one response. Its errors and correlations
are a numerical localization aid, not an estimate of benchmark-population
quality or a training acceptance result.

## Contract decisions

- The serving recipe retains two hashes: the A schedule's full
  `serving_config_sha256` still covers the complete saved serving object; the
  paired semantic hash is a separate field in the current runner. The reducer
  checks the full hash before using A/B/C outputs.
- The A/B semantic comparison excludes only the saved raw effective-config
  receipt. That raw receipt remains separately preserved and fully hashed.
  `port` and `parallel_config.data_parallel_base_port` are excluded from the
  semantic effective config because the historical B1/B2 receipts show they
  are process-allocation values. Other parallel fields remain hash-visible.
- ATOM's persistent worker-weight inventory is checked against the historical
  `torch.float4_e2m1fn_x2` weight dtype and exact packed weight/scale shapes.
  Lumen C's transient AITER operand receipt is independently required to use
  packed `torch.uint8` payloads; the two boundaries are intentionally distinct.
- C position tensors may use different shapes, so the reducer checks the
  recorded shape has exactly the unpadded full-sequence element count and that
  the raw tensor hash equals sequential int64 positions `0..S-1`. If the live
  actor uses another position scheme, reduction fails and needs an explicit
  adapter change rather than silently comparing misaligned rows.
- No genuine private A/B/C run artifacts were present during CPU development.
  Tests therefore validate the serialized schemas with a tiny NPY fixture;
  the first real reduction remains a validation gate for the live receipts.
