# Lumen training consistency bug candidates (working memory)

## Separate scope: 2026-11-19 clean-main MXFP4 RL lifecycle handoff

- CPU lifecycle and related contracts passed after adding guards for changed
  non-paged/request/StateRuntime geometry and for failed KV allocation retaining
  the sleep fence: **46 passed in 0.88s**. After adding the capacity receipt
  below, the full suite is **47 passed in 0.87s**; both are CPU-only evidence.
- Physical GPU0 model initialization passed on SMCI and reported an initial KV
  pool of **32,511 blocks**. Two diagnostic attempts stopped before sleep: the
  first used an unregistered EngineCore utility name; the second used public
  `collective_rpc`, which correctly refused a worker method outside its narrow
  allowlist. Neither attempt exercised lifecycle behavior or refit.
- Added `get_lumen_kv_cache_capacity` to the Lumen-RL lifecycle EngineCore
  handler. It uses the existing internal all-TP worker utility RPC, validates a
  nonnegative integer capacity, and returns a stamped utility response. Its CPU
  test failed first with the expected missing-handler `KeyError`, then passed
  after implementation (**1 passed**). The complete CPU contract suite passed
  after the change (**47 passed**). No ATOM source was changed.
- First and second failed GPU0 harness logs are preserved in the active
  workspace at `C:\Users\xdai\Documents\ChatGPT\codex 2\handoff-evidence\` as
  `smci-kv-wake-first-failure.raw.log` and
  `smci-kv-wake-second-failure.raw.log`.
- Next: use the new receipt in the same GPU0 sleep/refit/shrink probe; only
  proceed to eight-card off-mode after positive shrink and post-wake decode.

Runtime: MXFP4 Qwen3-8B aligned baseline (Lumen FSDP2 + ATOM rollout, TP1, 4+4 GPUs, MI355X).
Reference: accepted seq32 aligned runs; KL grade A (|kl|<=1e-4, k3<=1e-3, log_ppl_diff_max<=1e-2).
Evidence root: `C:\Users\xdai\Documents\mxfp4-rl-dev\results\mxfp4-alignment-next\`
and `...\results\pr48-analysis\`.

## Open candidate 1: intermittent oldLP anomaly (run1j step9, +4.49e-3 KL)

Observed (run1j step9):
- `rollout_corr/kl = +4.4866e-3`, `ppo_kl = -4.4867e-3` (exact opposites)
- `rollout_corr/log_ppl_diff = +3.5599e-3`, min ~ 0, max 2.85e-2; all position bins shifted, incl. pos_0_127
- `mismatch/abs_diff = 3.67e-7`, `frac_abs_gt_0.1 = 0`
- Code relations: `ppo_kl = S(old-new)/S`, `rollout_corr/kl = S(rlp-new)/S`,
  `mismatch/abs_diff = S|rlp-new|/S`; |kl| <= abs_diff must hold, so 4.49e-3 > 3.67e-7 means the
  reported streams cannot share one tensor set. From the identities: rollout ~= old (1.5e-7),
  old-new ~= -4.5e-3 => the anomaly is between oldLP recompute and update-forward newLP.
- Frequency 1 of 4 nine-step runs; not reproduced in 5-step/20-step runs.

Hypotheses:
- H1 deferred logprob D2H race (PR #48 record_stream): TESTED 2026-11-16. Run-scoped shim with a
  queue-time clone / consume-time compare over 5 steps: 0 corruption in 24,400 copies/rank
  (~97,600 total). `record_stream` fix run: 0 corruption, KL -1.6e-9/-6.8e-8. 20-step fix run:
  0 corruption in 97,400 copies/rank, KL worst 9.72e-6 (20/20 within 1e-4), mean@1 8/120 vs baseline
  12/120. => H1 not supported locally, but the race is real in code (no record_stream) and PR-documented;
  keep as defensive fix. 20-step evidence: pr48-a/step20-fix/.
- H2 oldLP computed with unmasked vocab / different denominator for one step: RULED OUT as the main cause.
  Real-model tail mass measured on Qwen3-8B (two real prompts, bf16, GPU): tail_mass_mean = 2.06e-6 /
  2.01e-6, offset(unmasked-masked) mean = -2.06e-6. Unmasked oldLP would shift LP by only ~2e-6,
  two orders below the 4.5e-3 anomaly. Mask code path is static (`LUMENRL_ATOM_OP_ALIGNMENT` branch,
  `LUMENRL_ATOM_TRUE_VOCAB_SIZE=151669` in manifest). H2 stays only as an instrumentation guard.
- H2b metric aggregation/denominator inconsistency: `|rollout_corr/kl|=4.49e-3 > mismatch/abs_diff=3.7e-7`
  is mathematically impossible from one tensor set; either streams got mixed across steps/ranks or
  `tok` differs between metric families. Needs direct per-step LP-stream instrumentation.
- H3 old/new forward path divergence (attention/kernel) for one step: attention q_len probe says the
  Triton varlen kernel is bitwise q_len-invariant (512/1024/2048/4096 keys); long-context bins normal
  in all non-anomalous runs; anomaly affects position 0 too. Low likelihood.
- H4 weight sync state / fingerprint mismatch for one step: unverified; add PR
  `LUMENRL_ALIGN_SYNC_WEIGHTS` fingerprint next.

Next steps: mask/logsumexp guard in oldLP path; per-step old-vs-new logprob stats; weight fingerprint;
if reproduced, double-compute oldLP on the same step to separate numerical path vs state pollution.

## Negative results (keep)

- Attention non-aligned (AITER varlen, no aligned config): KL 0.0367/0.0616/0.0599, no gen speedup.
- CUDA graphs with aligned attention: ValueError aligned Attention requires eager execution.
- ATOM ASM decode with aligned RoPE: ValueError aligned RoPE requires non-ext joint QKNorm Triton cache writer.
- q_len=1 vs full varlen on our aligned Triton kernel: bitwise identical (out/lse diff 0.0 at 512..4096 keys).

## Open candidate 2: sparse sampled-token rollout/actor logprob gaps (2026-11-19)

Question: whether the clean-main MXFP4 rollout and actor's pre-update logprob
recompute satisfy the approved sampled-token max gate (`1e-4`). This is
separate from the older post-update `old_log_probs` anomaly above.

Evidence:
- Off2 run `xdai-cleanmain-8-off2-1959455` (C1 off): callback step 1 aggregate
  `rollout_corr/kl=2.06526e-6` passed, but token max was `1.28225e-2`, with
  `frac_gt_1e-4=3.17712e-4` (2/6295). The candidate was stopped immediately;
  the preserved raw log is
  `results/rl-throughput-phase2/artifacts/smci-cleanmain-8-off2-1959455-token-gate-failed.raw.log`.
- Same-recipe diagnostic run `xdai-cleanmain-8-off2-token-debug-2058022`
  completed two callbacks. Step 1 passed token max (`2.69413e-5`, fraction 0).
  Step 2 aggregate KL `-4.47805e-7` passed, while token max was
  `3.92091e-3`, fraction `1.12905e-4` (1/8857). Strict validator rejected it.
- Gate-breach logging (no token contents) located that step-2 outlier at batch
  row 1 / absolute sequence column 3285 / response position 900:
  rollout logprob `-0.4021196067`, actor logprob `-0.3981986930`.
- The diagnostic replay did not reproduce the first run's exact outputs or
  fail in step 1. Thus the outlier is sparse and sample-dependent in the
  observed runs; nondeterminism and numerical-path explanations remain
  hypotheses, not root causes.
- Correction (2026-11-19): calling this a BF16 actor path was inaccurate.
  `optimizer_dtype: bf16` configures the FSDP2 mixed-precision parameter view;
  it does not mean that actor Linear GEMMs run in BF16. The SMCI off2 config has
  `quantization.training.mxfp4: true`; `LumenActorWorker` passes that setting to
  FSDP2, whose model setup calls `LumenConfig(format="mxfp4", scaling="blockwise",
  block_size=32).enable(model)`. The subsequent ATOM op-alignment adapter routes
  QKV, gate/up, attention output, and MLP down projections through Lumen MXFP4
  linear autograd functions. `compute_log_probs()` calls the same wrapped
  `_engine.module`, so that recompute uses the actor's MXFP4 Fprop when this
  install is active. Dgrad and Wgrad are also implemented with MXFP4 GEMMs for
  supported shapes, but Lumen currently has BF16 fallback branches for oversized
  Fprop operands, backward alignment misses, and rejected backward kernels.
- The preserved SMCI raw logs prove the FSDP2 worker initialized and ATOM rollout
  had 144 MXFP4 targets, but they do not contain the actor's `MXFP4 Actor enabled`
  receipt or per-phase Fprop/Dgrad/Wgrad execution receipts. Therefore the local
  configuration and source establish intended wiring; the old run logs do not
  independently prove that all actor phases executed MXFP4 without fallback.
- Read-only SMCI verification on 2026-11-19 found no active off2 container or
  launcher. Remote SHA256 matched the local files for `fsdp_backend.py`,
  `atom_op_alignment.py`, `actor_worker.py`, and `rollout_correction.py`, so the
  current training wiring and token diagnostics were already synchronized to
  the SMCI source tree. The pinned runtime Lumen `linear.py` on SMCI has SHA256
  `fccc90508884b12a4a22cf0d9377b03a959bfd15568bc9a7b2b473b3525b2819`; it
  contains the MXFP4 backward core and BF16 fallback branches. The prior run's
  source-hash receipt did not include that file, so its exact runtime revision
  is not pinned by the run manifest. No MXFP4 fallback warnings were found in
  the saved diagnostic raw log, but it has no positive per-phase receipt.
- Under `LUMENRL_ATOM_OP_ALIGNMENT=1`, `packed_token_log_probs` uses
  raw-vocabulary-masked `log_softmax` without temperature scaling, matching the
  documented raw logprobs returned by ATOM. An MXFP4 implementation/backend
  difference remains possible, but the observed logs do not support attributing
  the sparse `3.9e-3` outlier to a BF16-vs-MXFP4 actor precision difference or
  rule out a token/position issue.
- Both runs used the eight physical SMCI GPUs, 144 MXFP4 2D targets per rank,
  generation receipts matched across ranks, and C1 hit/fallback counters were
  zero. No throughput claim follows from these correctness-only runs.

Status: OPEN. Do not relax the approved threshold or start C1-on until the
outlier semantics are understood or a revised correctness gate is explicitly
approved. Current `rollout_correction.py` hash is already present on SMCI, and
the strict two-step validator rejected the diagnostic run; do not duplicate
that same off2 run. The sampled-token shift and left-padding mask logic were
reviewed and are position-aligned by construction. Next: reproduce one failing
sample through ATOM and the actor on the same tokens and pinned weights, while
capturing per-phase MXFP4 execution evidence; the exact runtime Lumen source
must be included in the receipt.
