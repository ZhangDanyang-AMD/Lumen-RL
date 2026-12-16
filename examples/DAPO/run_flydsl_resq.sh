#!/usr/bin/env bash
# Run against a private AITER overlay, never modify the host or stock image.
# DATA_ROOT contains Lumen-RL/, models/, math500.jsonl and optional pydeps/.
set -euo pipefail
root=${DATA_ROOT:?set DATA_ROOT to the host data directory}
image=${IMAGE:-xdai/lumen-rl-a4w4:v2}
mode=${1:-check}
case "$mode" in check|routes|flydsl|triton|bf16|train|longrun) ;; *) exit 2 ;; esac
base=/shm/Lumen-RL/examples/DAPO
args=(-v "$root:/shm")
if [[ $mode == flydsl || $mode == check || $mode == routes || $mode == train || $mode == longrun ]]; then
    overlay=$(mktemp -d "$root/dual.XXXXXXXX")
    docker run --rm --user "$(id -u):$(id -g)" "${args[@]}" --entrypoint python "$image" "$base/build_flydsl_resq.py" "/shm/${overlay##*/}"
    for file in fused_moe.py ops/flydsl/moe_kernels.py ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py ops/triton/gemm/grouped/sonic_mxfp4.py ops/triton/_triton_kernels/moe/sonicmoe/grouped_gemm_triton.py; do
        args+=(-v "$overlay/$file:/app/aiter-test/aiter/$file:ro")
    done
    if [[ -f $overlay/lumen/modules/sonic_moe.py ]]; then
        args+=(-v "$overlay/lumen/modules/sonic_moe.py:/workspace/ATOM/atomrl/lumen/modules/sonic_moe.py:ro")
    fi
    args+=(-e LUMENRL_SONIC_DUAL_A="${LUMENRL_SONIC_DUAL_A:-0}" -e AITER_FLYDSL_AOT_CACHE=0 -e ATOM_USE_TRITON_MOE=0 -e RESQ_TILE_M -e RESQ_FUSE -e RESQ_BENCH)
fi
if [[ $mode == longrun ]]; then
    if docker ps --format '{{.Names}}' | grep -Ex 'xdai-sm-warm|xdai_fullrl|xdai_dual_.*|xdai_verlref_.*' >/dev/null; then
        echo 'A rollout or training container is already active on this host' >&2
        exit 1
    fi
    cfg=${CONFIG_OVERRIDE:-examples/DAPO/configs/dapo_qwen3moe_a3b_ray_atom_mxfp4_verlref_longrun.yaml}
    docker run -d --name "xdai_verlref_rl_$(date +%s)" --network=host --ipc=host --ulimit memlock=-1:-1 \
        --tmpfs /tmp:rw,size=32g --device=/dev/kfd --device=/dev/dri --group-add=109 --group-add=44 \
        -e GPU_ARCHS=gfx950 -e HOME=/tmp -e AITER_JIT_DIR=/shm/aiter-jit-rl \
        -e TORCH_EXTENSIONS_DIR=/shm/torch -e TRITON_CACHE_DIR=/shm/triton \
        -v "${SCRATCH_HOST:-$root}:/scratch" -e DATA_ROOT=/shm -e SCRATCH_ROOT=/scratch \
        -e WANDB_MODE=offline -e WANDB_DIR=/shm/wandb -e WANDB_SILENT=true \
        -e HF_HOME=/shm/hfcache -e HF_HUB_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
        -e NCCL_TIMEOUT=7200 -e NCCL_CUMEM_ENABLE=0 -e HIP_FORCE_DEV_KERNARG=1 -e HSA_NO_SCRATCH_RECLAIM=1 \
        -e CUDA_DEVICE_MAX_CONNECTIONS=1 -e RAY_DEDUP_LOGS=0 -e LUMENRL_FP32_MOE_ROUTER=0 \
        -e RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES=1 -e RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1 \
        -e RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 -e ATOM_DISABLE_VLLM_PLUGIN=1 -e TORCHDYNAMO_DISABLE=1 \
        -e LUMENRL_LOCAL_VARLEN=1 -e LUMENRL_SONIC_DUAL_A=1 -e CFG="$cfg" \
        -e EXTRA_OVERRIDE="${EXTRA_OVERRIDE:-}" -e STEPS="${STEPS:-1000}" \
        --workdir /shm/Lumen-RL "${args[@]}" --entrypoint bash "$image" -lc '
            export PYTHONPATH=/shm/Lumen-RL/examples/DAPO/atom_aiter_shim:/shm/Lumen-RL:${PYTHONPATH:-}:/shm/pydeps
            mkdir -p /shm/wandb /scratch/ckpts /shm/data_cached/qwen3-8b-maxprompt1024
            ln -sf /shm/data/DAPO-Math-17k/data/dapo-math-17k.parquet /shm/data_cached/qwen3-8b-maxprompt1024/dapo-math-17k.filtered.parquet
            ln -sf /shm/data/AIME-2024/data/aime-2024.parquet /shm/data_cached/qwen3-8b-maxprompt1024/aime-2024.filtered.parquet
            extra=()
            if [[ -n $EXTRA_OVERRIDE ]]; then read -r -a extra <<< "$EXTRA_OVERRIDE"; fi
            exec python -u -m lumenrl.trainer.main --config "$CFG" "num_training_steps=$STEPS" "${extra[@]}" > /shm/verlref_rl_$(date +%s).log 2>&1'
    exit
fi
if [[ $mode == train ]]; then
    # Dedicated 8-GPU EP8 host. Never remove a running container on relaunch.
    if docker ps --format '{{.Names}}' | grep -Ex 'xdai-sm-warm|xdai_fullrl|xdai_dual_.*' >/dev/null; then
        echo 'A rollout or training container is already active on this host' >&2
        exit 1
    fi
    docker run -d --name "xdai_dual_rl_$(date +%s)" --network=host --ipc=host --ulimit memlock=-1:-1 \
        --tmpfs /tmp:rw,size=32g --device=/dev/kfd --device=/dev/dri --group-add=109 --group-add=44 \
        -e GPU_ARCHS=gfx950 -e HOME=/tmp -e AITER_JIT_DIR=/shm/aiter-jit-rl \
        -e TORCH_EXTENSIONS_DIR=/shm/torch -e TRITON_CACHE_DIR=/shm/triton \
        -e DATA_ROOT=/shm -e TRAIN_FILE=/shm/data/DAPO-Math-17k/data/dapo-math-17k.parquet \
        -e WANDB_MODE=offline -e WANDB_DIR=/shm/wandb -e WANDB_SILENT=true \
        -e HF_HOME=/shm/hfcache -e HF_HUB_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
        -e NCCL_TIMEOUT=7200 -e NCCL_CUMEM_ENABLE=0 -e HIP_FORCE_DEV_KERNARG=1 -e HSA_NO_SCRATCH_RECLAIM=1 \
        -e CUDA_DEVICE_MAX_CONNECTIONS=1 -e RAY_DEDUP_LOGS=0 -e LUMENRL_FP32_MOE_ROUTER=0 \
        -e RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES=1 -e RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1 \
        -e RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 -e ATOM_DISABLE_VLLM_PLUGIN=1 -e TORCHDYNAMO_DISABLE=1 \
        -e DENSE_REUSE="${DENSE_REUSE:-0}" -e BF16_MODULES="${BF16_MODULES:-[]}" \
        -e ATOM_R3="${ATOM_R3:-0}" -e LUMENRL_LOCAL_VARLEN="${LUMENRL_LOCAL_VARLEN:-0}" -e ACTOR_BUDGET="${ACTOR_BUDGET:-8192}" \
        -e RESQ_GRAPH="${RESQ_GRAPH:-0}" -e STEPS="${STEPS:-1000}" --workdir /shm/Lumen-RL "${args[@]}" --entrypoint bash "$image" -lc '
            export PYTHONPATH=/shm/Lumen-RL/examples/DAPO/atom_aiter_shim:/shm/Lumen-RL:${PYTHONPATH:-}:/shm/pydeps
            mkdir -p /shm/wandb
            eager=true
            if [[ $RESQ_GRAPH == 1 ]]; then eager=false; fi
            packed=()
            if [[ $LUMENRL_LOCAL_VARLEN == 1 ]]; then
                packed=(policy.training.megatron_cfg.enable_dynamic_batch=true
                        policy.training.megatron_cfg.use_packed_sequences=true
                        "policy.training.megatron_cfg.max_tokens_per_gpu=$ACTOR_BUDGET")
            fi
            if [[ $ATOM_R3 == 1 ]]; then
                [[ $LUMENRL_LOCAL_VARLEN == 1 ]] || exit 2
                packed+=(moe.r3.enabled=true moe.r3.rollout_replay=true moe.r3.replay_mode=hard_assignment logger.wandb.name=qwen3-30b-a3b-moeresq-atom-r3-tis)
            fi
            if [[ $DENSE_REUSE == 1 ]]; then
                eager=false
                packed+=(quantization.rollout.mxfp4_fp4_only=true
                        "quantization.rollout.mxfp4_bf16_modules=$BF16_MODULES"
                        policy.generation.atom_cfg.engine_kwargs.compilation_config.level=3
                        "policy.generation.atom_cfg.engine_kwargs.compilation_config.cudagraph_capture_sizes=[1,2,3,4,5,6,7,8]")
            fi
            exec python -u -m lumenrl.trainer.main --config examples/DAPO/configs/dapo_qwen3moe_a3b_ray_atom_mxfp4_moe_resq.yaml "num_training_steps=$STEPS" "policy.generation.vllm_cfg.enforce_eager=$eager" "${packed[@]}" > /shm/dual_rl_$(date +%s).log 2>&1'
    exit
fi
args+=(--entrypoint python -e RESQ_GRAPH)
if [[ $mode == routes ]]; then
    args+=(-e TEST_COMPILE_LEVEL -e TEST_BF16_MODULES)
    command=("$base/check_atom_r3.py")
elif [[ $mode == check ]]; then
    command=("$base/check_flydsl_resq.py")
    args+=(-e MODEL=/shm/models/Qwen3-30B-A3B-Base)
else
    command=("$base/eval_flydsl_resq.py" "$mode" --out "/shm/m500_${mode}_${GPU:-0}_$(date +%s).json")
fi
docker run --rm --name "xdai_dual_${mode}_${GPU:-0}" --device=/dev/kfd --device=/dev/dri --group-add=109 --group-add=44 \
    --shm-size=32g -e HIP_VISIBLE_DEVICES="${GPU:-0}" -e HF_HUB_OFFLINE=1 -e GPU_ARCHS=gfx950 \
    -e HOME=/tmp -e AITER_JIT_DIR=/shm/aiter-jit-rl \
    -e PYTHONPATH="$base/atom_aiter_shim:/shm/Lumen-RL:/workspace/ATOM/atomrl:/app/aiter-test:/shm/pydeps" \
    "${args[@]}" "$image" -u "${command[@]}"
