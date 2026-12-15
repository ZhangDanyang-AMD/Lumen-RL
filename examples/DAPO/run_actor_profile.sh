#!/usr/bin/env bash
# On an exclusive EP8 host, with DATA_ROOT containing Lumen-RL and models/.
# Optionally wait for a specific run to complete successfully. No live reload.
set -euo pipefail
cd "${DATA_ROOT:?need DATA_ROOT}"
if [[ -n ${AFTER_CONTAINER:-} ]]; then
    status=$(docker wait "$AFTER_CONTAINER")
    if [[ $status != 0 ]]; then echo "preceding training exited $status; not claiming its GPUs"; exit 1; fi
fi
idle() {
    rocm-smi --showmemuse | awk '/VRAM%/ {n++; if ($NF != 0) used++} END {exit !(n==8 && !used)}'
}
for i in {1..60}; do
    if idle && sleep 5 && idle; then break; fi
    sleep 30
done
idle || { echo 'EP8 host busy'; exit 1; }
base=/shm/Lumen-RL/examples/DAPO
image=${IMAGE:-xdai/lumen-rl-a4w4:v2}
args=(--rm --device=/dev/kfd --device=/dev/dri --group-add=109 --group-add=44 --shm-size=32g
    -v "$PWD:/shm" -e GPU_ARCHS=gfx950 -e HOME=/tmp -e TORCHDYNAMO_DISABLE=1
    -e AITER_JIT_DIR=/shm/aiter-jit-rl -e TRITON_CACHE_DIR=/shm/triton
    -e TORCH_EXTENSIONS_DIR=/shm/torch -e CUDA_DEVICE_MAX_CONNECTIONS=1 -e OMP_NUM_THREADS=1
    -e HIP_FORCE_DEV_KERNARG=1 -e HSA_NO_SCRATCH_RECLAIM=1 -e AITER_FLYDSL_AOT_CACHE=0
    -e PYTHONPATH="$base/atom_aiter_shim:/shm/Lumen-RL:/workspace/ATOM/atomrl:/app/aiter-test:/workspace/megatron_lm:/shm/pydeps")
if [[ ${LUMENRL_SONIC_DUAL_A:-0} == 1 ]]; then
    overlay=$(mktemp -d "$PWD/sonic.XXXXXXXX")
    docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/shm" --entrypoint python "$image" "$base/build_flydsl_resq.py" "/shm/${overlay##*/}"
    for file in ops/triton/gemm/grouped/sonic_mxfp4.py ops/triton/_triton_kernels/moe/sonicmoe/grouped_gemm_triton.py; do
        args+=(-v "$overlay/$file:/app/aiter-test/aiter/$file:ro")
    done
    args+=(-e LUMENRL_SONIC_DUAL_A=1)
fi
docker run "${args[@]}" -e HIP_VISIBLE_DEVICES=0 --entrypoint python "$image" "$base/check_local_varlen.py"
sleep 5
idle || exit 1
docker run "${args[@]}" --name xdai_ep8_probe -e R3_CHECK -e LAYERS=48 -e TAIL=4 -e LEN=768 -e REPEATS=5 \
    -e MODES=serial,separate_thd,packed,lm --entrypoint torchrun "$image" --standalone --nproc_per_node=8 "$base/profile_actor_ep8.py"
