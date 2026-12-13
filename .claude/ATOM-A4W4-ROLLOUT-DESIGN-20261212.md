# Full MoE MXFP4 RL with ATOM rollout — design + plan (2026-12-12)

Goal: complete reward-driven DAPO loop, Qwen3-30B-A3B, **ATOM rollout whose MoE forward
is numerically aligned to the Sonic a4w4 training recipe** (same operator + precision),
with the EP→fused weight-sync bridge.

## The alignment is by construction (same aiter MXFP4), not a new kernel
- Training experts: Sonic `moe_pre_routed_a4w4` = AITER MXFP4 **W1x32 / A1x32** (E2M1 weight
  + E2M1 activation, E8M0 1x32 block scale).
- ATOM rollout experts: ATOM already ships `Nvfp4MoEMethod` + an *online* per-layer MXFP4
  conversion (`atom/model_ops/moe.py`, `atom/quant_spec.py`), and its `apply()` routes through
  AITER `fused_experts(..., quant_type=QuantType.per_1x32, ...)`. `QuantType.per_1x32` **is**
  the W1x32/A1x32 MXFP4 recipe -- the same AITER MXFP4 MoE math as Sonic.
- Dense linears (qkv/proj/lm_head) in rollout: the existing `lumenrl/engine/inference/
  mxfp4_model_runner.py::MXFP4ModelRunner` already runs them through `mxfp4.linear` (gemm_afp4wfp4
  + ResQ) -- the SAME dense op the training-attention wrapper uses. Aligned.
So "算子对齐/精度对齐" reduces to: route the rollout's routed-experts through `per_1x32` MXFP4
(not weight-only), and the dense linears through the existing MXFP4ModelRunner (resq=act).

## The real work: EP layout + weight sync
ATOM's MoE weight sync (`atom_moe_weight_sync.py::require_unsharded_experts`) **raises on TP>1
or EP>1**: ATOM's `w13_weight (E,2I,H)` / `w2_weight (E,H,I)` must be the *full, unsharded*
fused experts; under Megatron EP each rank holds only its experts -> shapes stop matching ->
sync skips the experts (stale rollout). Two options:
1. **Train EP1 (DP8)** so every rank holds all 128 experts unsharded -> the fused export matches
   ATOM 1:1 and the existing sync works. Memory: 128 experts bf16 ~57 GB + attn, fp32 master/Adam
   sharded across DP8; fits one MI350X (288 GB). **Recommended first path.**
2. Keep EP8 and add an EP all-gather of experts before export (drive the ATOM loader per expert).
   More code; defer.

Expert export under our recipe: training experts are `SonicMoEExperts` storing **stacked**
`w1 (E,H,2I)` / `w2 (E,I,H)` (transposed). The weight export must emit ATOM's fused layout
`gate_up_proj = w1.transpose(1,2) -> (E,2I,H)` and `down_proj = w2.transpose(1,2) -> (E,H,I)`.
This is the one concrete code change: teach the Megatron->rollout MoE export to read
`SonicMoEExperts.w1/w2` (bf16 masters) and transpose, instead of Megatron `linear_fc{1,2}.weight{i}`.
ATOM then online-converts those bf16 masters to per_1x32 MXFP4 on load / `_complete_sync`,
matching the training-side packing.

## Config (megatron EP1 + ATOM a4w4 rollout + mxfp4 recipe + R3 + wandb)
`examples/DAPO/configs/dapo_qwen3moe_a3b_ray_atom_mxfp4_moe_ep1.yaml` (new):
- policy.training_backend: megatron_native; generation_backend: atom; EP=1 (unsharded experts).
- megatron_cfg.mxfp4_moe_expert_recipe=a4w4, mxfp4_attn_linear_recipe=a4w4 (once the gemm_afp4wfp4
  contract double-register is fixed), mxfp4_num_last_layers_bf16=4, moe_router_dtype=fp32,
  SONIC_MOE_MXFP4_WGRAD=0 (bf16 Wgrad, validated faster+more accurate).
- quantization.rollout.precision=mxfp4, mxfp4_resq=act, num_last_layers_in_bf16=4
  (-> LUMENRL_ROLLOUT_MXFP4 drives MXFP4ModelRunner for dense + ATOM per_1x32 for experts).
- generation.atom_cfg.transport=ray_http; moe.r3.rollout_replay=true (R3 ON, the point of MoE RL).
- logger.wandb_enabled=true.

## Validation ladder
1. EP1 a4w4 training update smoke (reuse moe_rl_step.py with EP=1) -> loss/grad finite.
2. Rollout==training numerical alignment: one prompt, compare ATOM a4w4 rollout logprobs vs the
   Megatron a4w4 actor logprobs -> R3 flip rate -> 0 (the alignment that makes MoE RL correct).
3. Weight sync coverage: assert the experts are actually updated in ATOM each step
   (`assert_weight_sync_coverage`) -> no silent stale experts.
4. Short reward-driven DAPO (STEPS=30) on DAPO-Math-17k -> accuracy/reward moves, R3 kl small.
5. Long run + wandb.

## Image (single full-stack, verified)
dense-RL image `d3ed44061740` (ray+ATOM+Megatron core+training+lumen) + newer aiter(+version-1
wgrad)/lumen overlay + mounted lumenrl `dev/mxfp4-moe-rl-20261210` + pip wandb. a4w4 forward +
BF16_WGRAD_API=1 verified on it; my lumenrl + atom_engine + megatron_native_engine import clean.
Dataset DAPO-Math-17k downloading to /dev/shm/xdai-gbt350/data.
