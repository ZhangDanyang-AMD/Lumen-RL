# W1×32 ResQ Dense Training Overlay

## Overview

W1×32 MXFP4 RL training with **ResQ dense activation-residual compensation** on
layers 0-31, BF16 on layers 32-35 (last 4) + lm_head.

Based on `native-final3/overlay/` (commit d8f478f) with 11 additional fixes.

## Recipe

```
Layers 0-31:  W1×32 MXFP4 (E2M1 FP4 + E8M0 scale, Even/RTN)
              + ResQ dense (activation residual: Q(x-decode(Q(x))) @ W_fp4)
              Forward:  main + act_corr (fused single GEMM on sampler, W read once)
              Backward: main only (act_corr detached, dgrad ≈ 0 under STE → stable)
Layers 32-35: BF16
lm_head:      BF16
```

## Key Environment Variables

```bash
LUMENRL_W1_LAST5=1              # W1 dual-quant adapter + FSDP bypass
LUMENRL_W1_RESQ_WRES=1          # Residual total switch
LUMENRL_W1_RESQ_ACT_ONLY=1     # Act-corr only (stable); no w_corr
AMD_MXFP4_WEIGHT_GROUP_ROWS=1   # W1×32 blocking
LUMENRL_W1_RESQ_FUSED=1        # (optional) Actor fusion for o_proj/down_proj — needs validation
```

## Changes from native-final3 baseline

### Weight sync fixes (8)
1. `native_aiter_import_compat.py`: OP_ALIGNMENT W1_LAST5 override
2. `atom_ray_server.py`: SHM transport (HIP IPC broken) + per-bucket re-read
3. `atom_ray_server.py`: CoreManager weight_reload block clear
4. `lifecycle_main.py`: EngineCore clear_weight_reload_block utility command
5. `refit_main.py`: _reload_refusal override for MXFP4
6. `refit_main.py`: _get_packed_shard_order fallback from _get_packed_modules_mapping
7. `rl_trainer.py`: post-sync alignment check W1 override + SHM force
8. `atom_ray_server.py`: SHM per-bucket re-read (accuracy=0 crash fix)

### ResQ dense integration (2)
9. `w1_resq_wres.py` + actor wrappers + sampler: act_corr detach forward
10. `atom_ray_server.py`: env propagation (RESQ_WRES/ACT_ONLY/WRES_FP4)

### Actor GEMM fusion (1, gated, needs validation)
11. `MXFP4ResQDenseFunction` in `w1_resq_wres.py` + `linear.py` intercept
    Gated on `LUMENRL_W1_RESQ_FUSED=1` (off by default)

## New files
- `w1_resq_wres.py`: ResQ dense helper (decode, fp4_gemm, main_plus_act_fused, MXFP4ResQDenseFunction)
- `w1_shared_recipe.py`: W1×32 shared quantization producer (quantize_weight_dual)
- `auto_resume_supervisor.sh`: Auto-resume on crash (docker wait + checkpoint resume)
- `test_resq_wres.py`: Single-GPU numerical validation (5 checks)

## Results

Rollout quality: 17/448 (3.8%) vs plain W1×32 12/448 (2.7%) vs BF16 39/448 (8.7%)
Training: Stable 400+ steps, accuracy 12% → 57% (peak), auto-resume supervisor.
GEMM fusion: Sampler validated (rrmse=0, +13% throughput). Actor gated off (pending validation).
