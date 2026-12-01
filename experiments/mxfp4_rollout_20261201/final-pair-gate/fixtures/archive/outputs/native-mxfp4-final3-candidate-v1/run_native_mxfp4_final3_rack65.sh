#!/usr/bin/env bash
# Short real MXFP4 RL run (Qwen3-8B, TP1/DP8, response cap 4096, xdapo1001103) on rack65-6.
# Usage: run_rl2step_rack65.sh TAG
# Candidate selection (environment, all optional):
#   RL2_PRECISION=mxfp4|bf16bf16  MXFP4 actor + aligned MXFP4 rollout (default) or BF16/BF16 reference
#   RL2_STEPS=2                   requested training steps
#   RL2_LUMENRL=Lumen-RL          Lumen-RL checkout under $H/code to mount (e.g. Lumen-RL-c4)
#   RL2_C1=1                      ATOM_ALIGNED_KV_PACK for the MXFP4 arm (forced 0 for bf16bf16)
#   RL2_ALIGNED_GRAPH=0           C4: LUMEN_ATOM_ALIGNED_GRAPH=1 plus decode graph engine kwargs
#   RL2_EXTRA_ENV="K=V ..."       extra container env for later candidates (C3, RoPE cache, ...)
#   RL2_ACTOR_PROFILE_CALL=N      torch.profiler on the Nth actor update_policy call (traces stay in the run dir)
#   RL2_EXTRA_ENV="RL2_JITFIX=1 RL2_FSDP_PREFETCH=2"  rl_compat shims (any RL2_* key chains rl_compat)
#   RL2_RUNTIME_SRC=<dir under $S> Lumen runtime mounted at /runtime/src (default r2mx-opalign2 runtime)
#   RL2_STATIC_DISPATCH=1         LUMEN_MXFP4_STATIC_DISPATCH=1 with an empty table built in-container
#                                 from the live identities (every GEMM explicit plain Triton)
#   RL2_CAPTURE_MAX=32            C4 decode graph capture sizes 1..N
#   RL2_RESHARD=true|false        FSDP2 reshard_after_forward
#   RL2_TRAIN_GBS=14              policy.train_global_batch_size (rows per update = N//8*8)
#   RL2_TRITON_CACHE_SEED=<TAG>   start from a copy of that earlier run's triton-cache (warm JIT)
#   RL2_MAX_TOK=5120              policy.max_token_len_per_gpu (0 = one row per micro-batch)
#   RL2_SET="a.b=v c.d=w"         extra existing-key overrides (rl2_make_config.py --set)
#   RL2_TIMEOUT_S=auto            trainer timeout; auto scales with steps, rollout rows, filter rounds,
#                                 update rows and validations (rl2_budget.py); also sets the actor-update timeout
#   RL2_LONGRUN=1                 FINAL only: keep the base checkpoint schedule (save_steps/save_total_limit)
set -euo pipefail

S=/dev/shm/xdai-rack65-20261124
RUN_USER=amd
SHM=$S/shm
HF_CACHE=$S/hf
PROTO=$S/mxfp4-rl-prototype
export DOCKER_HOST=unix:///var/run/docker.sock
H=$S/atom-main-migration-20261118
D=$H/code
IMAGE=7e88217bda74072f418157e6f637726030df36537a81209c26b6691971a0b888
LOCK=$S/.rl-perf.lock
POLICY=
BF16_POLICY=$SHM/r2mx-opalign2-20261110/atom-bf16-policy.json
MAP=$H/configs/rack65-physical-gpu-map.json
MODEL=/hf/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
RENDER=(renderD136 renderD152 renderD144 renderD128 renderD168 renderD184 renderD176 renderD160)

if [[ ${1:-} != --locked ]]; then
  TAG=${1:?usage: $0 TAG}
  exec /bin/bash "$H/configs/smci_with_rl_perf_lock.sh" /bin/bash "$0" --locked "$TAG"
fi
[[ $(readlink /proc/$$/fd/9 2>/dev/null || true) == "$LOCK" ]] || {
  echo "NO-GO performance lock not held" >&2; exit 75;
}
TAG=${2:?tag required}
LUMENRL_NAME=${RL2_LUMENRL:-Lumen-RL-final}
[[ $LUMENRL_NAME == Lumen-RL-final ]] || { echo "NO-GO FINAL A/B requires the formal Lumen-RL-final checkout" >&2; exit 3; }
LUMENRL=$D/$LUMENRL_NAME
RUN_ROOT=$H/results/rl2-$TAG-rack65
POLICY=$RUN_ROOT/qualified_attention/attention-policy-7e.json
PRECISION=${RL2_PRECISION:-mxfp4}
STEPS=${RL2_STEPS:-2}
C1=${RL2_C1:-1}
GRAPH=${RL2_ALIGNED_GRAPH:-0}
RUNTIME_SRC=${RL2_RUNTIME_SRC:-$SHM/r2mx-opalign2-20261110/runtime}
STATIC=${RL2_STATIC_DISPATCH:-0}
CAPTURE_MAX=${RL2_CAPTURE_MAX:-32}
RESHARD=${RL2_RESHARD:-true}
TRAIN_GBS=${RL2_TRAIN_GBS:-14}
CACHE_SEED=${RL2_TRITON_CACHE_SEED:-}
MAX_TOK=${RL2_MAX_TOK:-5120}
TIMEOUT_S=${RL2_TIMEOUT_S:-auto}
FINAL=${RL2_FINAL:-0}
GRAPH_MAX=${RL2_GRAPH_MAX:-64}
NATIVE_MXFP4=${RL2_FINAL_NATIVE_MXFP4_GRAPH:-0}
ACTOR_HWQ=${RL2_ACTOR_HWQ:-}
LONGRUN=${RL2_LONGRUN:-0}
DATA_DIR=$S/data
read -r -a SETS <<< "${RL2_SET:-}"
read -r -a EXTRA <<< "${RL2_EXTRA_ENV:-}"
read -r -a EXCLUDE_LAYERS <<< "${RL2_EXCLUDE_LAYER:-}"
[[ $TAG =~ ^[A-Za-z0-9_-]+$ ]] || { echo "tag must contain only letters, digits, _ or -" >&2; exit 2; }
[[ $PRECISION == mxfp4 || $PRECISION == bf16bf16 ]] || { echo "RL2_PRECISION must be mxfp4 or bf16bf16" >&2; exit 2; }
[[ $STEPS =~ ^[1-9][0-9]*$ ]] || { echo "RL2_STEPS must be positive" >&2; exit 2; }
[[ $LUMENRL_NAME =~ ^Lumen-RL[A-Za-z0-9_-]*$ ]] || { echo "RL2_LUMENRL must name a Lumen-RL checkout" >&2; exit 2; }
[[ $C1 == 0 || $C1 == 1 ]] && [[ $GRAPH == 0 || $GRAPH == 1 ]] || { echo "RL2_C1/RL2_ALIGNED_GRAPH must be 0 or 1" >&2; exit 2; }
for kv in "${EXTRA[@]}"; do
  [[ $kv =~ ^[A-Z][A-Z0-9_]*=[A-Za-z0-9_./:,-]*$ ]] || { echo "invalid RL2_EXTRA_ENV item: $kv" >&2; exit 2; }
  [[ $kv != WANDB* && $kv != SWANLAB* ]] || { echo "W&B/SwanLab env is not allowed" >&2; exit 2; }
done
[[ $RUNTIME_SRC == "$S"/* && -d $RUNTIME_SRC/lumen/ops/quantize ]] || { echo "RL2_RUNTIME_SRC must be a Lumen runtime under $S" >&2; exit 2; }
[[ $STATIC == 0 || $STATIC == 1 ]] || { echo "RL2_STATIC_DISPATCH must be 0 or 1" >&2; exit 2; }
[[ $CAPTURE_MAX =~ ^[1-9][0-9]*$ ]] && (( CAPTURE_MAX <= 32 )) || { echo "RL2_CAPTURE_MAX must be 1..32" >&2; exit 2; }
[[ $RESHARD == true || $RESHARD == false ]] || { echo "RL2_RESHARD must be true or false" >&2; exit 2; }
[[ $TRAIN_GBS =~ ^[1-9][0-9]*$ ]] && (( TRAIN_GBS >= 8 )) || { echo "RL2_TRAIN_GBS must be >= 8" >&2; exit 2; }
[[ $MAX_TOK =~ ^[0-9]+$ ]] || { echo "RL2_MAX_TOK must be a non-negative integer" >&2; exit 2; }
[[ $TIMEOUT_S == auto || $TIMEOUT_S =~ ^[1-9][0-9]*$ ]] || { echo "RL2_TIMEOUT_S must be auto or seconds" >&2; exit 2; }
SET_ARGS=()
for kv in "${SETS[@]}"; do
  [[ $kv =~ ^[a-z_][a-z0-9_.]*=[A-Za-z0-9_./:-]*$ ]] || { echo "invalid RL2_SET item: $kv" >&2; exit 2; }
  SET_ARGS+=(--set "$kv")
done
if [[ $STATIC == 1 ]]; then
  [[ $PRECISION == mxfp4 ]] || { echo "static MXFP4 dispatch needs the MXFP4 arm" >&2; exit 2; }
  [[ -s $RUNTIME_SRC/lumen/ops/quantize/mxfp4_static_dispatch.py ]] || {
    echo "NO-GO RL2_STATIC_DISPATCH=1 but $RUNTIME_SRC has no mxfp4_static_dispatch.py" >&2; exit 3;
  }
fi
[[ $CAPTURE_MAX == 32 || $GRAPH == 1 ]] || { echo "RL2_CAPTURE_MAX needs RL2_ALIGNED_GRAPH=1" >&2; exit 2; }
[[ $FINAL == 0 || $FINAL == 1 ]] || { echo "RL2_FINAL must be 0 or 1" >&2; exit 2; }
[[ $NATIVE_MXFP4 == 0 || $NATIVE_MXFP4 == 1 ]] || { echo "RL2_FINAL_NATIVE_MXFP4_GRAPH must be 0 or 1" >&2; exit 2; }
[[ $FINAL == 1 ]] || { echo "NO-GO native-graph candidate only supports the frozen 3-step FINAL recipe" >&2; exit 2; }
[[ $PRECISION != mxfp4 || $NATIVE_MXFP4 == 1 ]] || { echo "NO-GO this candidate pairs BF16 native graph with MXFP4 native graph; aligned C4 remains separate" >&2; exit 2; }
[[ -z $ACTOR_HWQ || $ACTOR_HWQ =~ ^[1-9][0-9]?$ ]] || { echo "RL2_ACTOR_HWQ must be 1..99" >&2; exit 2; }
if [[ $FINAL == 1 ]]; then
  # FINAL recipe (big-recipe/RECIPE.md): every non-precision/optimization setting comes from the base yaml.
  [[ $GRAPH_MAX == 64 && $STEPS == 3 && $C1 == 0 && $LONGRUN == 0 ]] || {
    echo "NO-GO FINAL A/B requires steps=3, graph_max=64, C1=0 and longrun=0" >&2; exit 2;
  }
  [[ $TRAIN_GBS == 14 && $MAX_TOK == 5120 && ${#SETS[@]} == 0 && $CAPTURE_MAX == 32 && $STATIC == 0 ]] || {
    echo "NO-GO FINAL recipe: old recipe knobs (TRAIN_GBS/MAX_TOK/SET/CAPTURE_MAX/STATIC) are not allowed" >&2; exit 2;
  }
  if [[ $PRECISION == mxfp4 ]]; then
    if [[ $NATIVE_MXFP4 == 1 ]]; then
      [[ $GRAPH == 0 && ${#EXCLUDE_LAYERS[@]} == 1 && ${EXCLUDE_LAYERS[0]} == lm_head && ${#EXTRA[@]} == 0 ]] || {
        echo "NO-GO native MXFP4 FINAL requires C4=0, one lm_head exclusion and no EXTRA_ENV" >&2; exit 2;
      }
      [[ -s $RUN_ROOT/overlay/lumenrl/engine/inference/atom_patch/native_mxfp4_preflight.py && \
         -s $RUN_ROOT/overlay/lumenrl/engine/inference/atom_patch/native_aiter_import_compat.py && \
         -s $RUN_ROOT/overlay/lumenrl/engine/inference/atom_ray_server.py && \
         -s $RUN_ROOT/overlay/lumenrl/trainer/rl_trainer.py ]] || {
        echo "NO-GO native MXFP4 route overlay missing" >&2; exit 3;
      }
    else
      [[ $GRAPH == 1 && ${#EXCLUDE_LAYERS[@]} == 1 && ${EXCLUDE_LAYERS[0]} == lm_head && ${#EXTRA[@]} == 1 && ${EXTRA[0]} == LUMEN_ATOM_ALIGNED_GRAPH_PAGED=1 ]] || {
        echo "NO-GO MXFP4 FINAL arm requires C4+paged, one lm_head exclusion and no other EXTRA_ENV" >&2; exit 2;
      }
      [[ -s $D/Lumen-RL-final/lumenrl/engine/inference/atom_patch/aligned_paged_attention.py ]] || {
        echo "NO-GO formal Lumen-RL checkout lacks aligned paged attention" >&2; exit 3;
      }
    fi
  else
    [[ $GRAPH == 0 && ${#EXTRA[@]} == 0 && ${#EXCLUDE_LAYERS[@]} == 0 ]] || {
      echo "NO-GO BF16 FINAL arm requires no aligned-graph candidate and no MXFP4 exclusions" >&2; exit 2;
    }
  fi
  [[ $PRECISION == mxfp4 || $NATIVE_MXFP4 == 0 ]] || { echo "NO-GO native MXFP4 route requires MXFP4 precision" >&2; exit 2; }
  [[ -z ${RACK65_SKIP_EXTERNAL_KFD_PREFLIGHT_BY_USER_DECISION:-} ]] || {
    echo "NO-GO skip-based KFD override is forbidden" >&2; exit 3;
  }
  [[ -s $DATA_DIR/.sha256-verified ]] || { echo "NO-GO FINAL data under $DATA_DIR not verified" >&2; exit 3; }
fi
if [[ $PRECISION == bf16bf16 ]]; then
  C1=0
  [[ $GRAPH == 0 && ${#EXTRA[@]} == 0 && $STATIC == 0 ]] || { echo "BF16/BF16 reference takes no candidates" >&2; exit 2; }
  [[ $FINAL == 1 || $RESHARD == true ]] || { echo "BF16/BF16 reference keeps reshard_after_forward" >&2; exit 2; }
fi

if [[ -n $CACHE_SEED ]]; then
  [[ $CACHE_SEED =~ ^[A-Za-z0-9_-]+$ && -d $H/results/rl2-$CACHE_SEED-rack65/triton-cache ]] || {
    echo "RL2_TRITON_CACHE_SEED must name an earlier run with a triton-cache" >&2; exit 2;
  }
fi
COMPAT_SHIMS=0
for kv in "${EXTRA[@]}"; do
  if [[ $kv == RL2_* ]]; then COMPAT_SHIMS=1; fi
done
[[ $(id -un) == "$RUN_USER" ]] || { echo "NO-GO wrong host user" >&2; exit 2; }
[[ ${SMCI_WANDB_SYNC:-0} == 0 ]] || { echo "NO-GO W&B upload is disabled on rack65-6" >&2; exit 2; }

[[ $(sha256sum "$LUMENRL/lumenrl/trainer/rl_trainer.py" | awk '{print $1}') == \
  a75c2d6aba7347a799b3f6068550c02570a84350b302ead1aa24e6166d2abd7e ]] || {
  echo "NO-GO native graph receipt trainer base source identity changed" >&2; exit 3;
}
[[ $(sha256sum "$LUMENRL/lumenrl/engine/inference/atom_ray_server.py" | awk '{print $1}') == \
  a41f13f1ea8ebff7d5c14b69810c99669bec880f02964654b53b31f24a74583c ]] || {
  echo "NO-GO graph receipt atom_ray_server base source identity changed" >&2; exit 3;
}
[[ $(sha256sum "$LUMENRL/lumenrl/engine/inference/atom_patch/refit_main.py" | awk '{print $1}') == \
  678abbffc5cf69f9d58b940b107823d844c05170db050f6a08a31bba932f6831 ]] || {
  echo "NO-GO native refit base source identity changed" >&2; exit 3;
}
for prior in kfd-preflight-verified.json module-import-receipts.json paged-selfcheck-receipt.json attention-qualification-verified.json \
  train.log train-config.yaml start-utc.txt end-utc.txt rl2-summary.json native-graph-window.txt native-graph-receipts.json \
  source-and-policy.sha256 budget.txt gpu-status-before.txt gpu-status-after.txt ckpt plasma tmp triton-cache flydsl-cache; do
  [[ ! -e $RUN_ROOT/$prior ]] || { echo "refusing to reuse pre-existing output $RUN_ROOT/$prior" >&2; exit 3; }
done
if [[ $FINAL == 1 && $PRECISION == mxfp4 && $NATIVE_MXFP4 == 0 ]]; then
  python3 "$RUN_ROOT/rl2_verify_final_attention_qualification.py" --root "$RUN_ROOT/qualified_attention" --receipt-out "$RUN_ROOT/attention-qualification-verified.json"
fi
KFD_RECEIPT=${RL2_KFD_RECEIPT:-$RUN_ROOT/gate/kfd-preflight.json}
[[ -r $KFD_RECEIPT ]] || { echo "NO-GO missing external KFD receipt: $KFD_RECEIPT" >&2; exit 3; }
python3 "$RUN_ROOT/rl2_verify_kfd_receipt.py" "$KFD_RECEIPT" "sha256:$IMAGE" "$RUN_ROOT/kfd-preflight-verified.json"
KFD_RECEIPT_SHA=$(sha256sum "$KFD_RECEIPT" | awk '{print $1}')
KFD_GATE_STATUS="EXTERNAL_KFD_PREFLIGHT=pass receipt_sha256=$KFD_RECEIPT_SHA"
echo "$KFD_GATE_STATUS"
NAME=${RL2_CONTAINER_NAME:-xdai-rl2-8gpu-$TAG}
[[ $NAME =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "invalid RL2_CONTAINER_NAME" >&2; exit 2; }
CIDFILE=${RL2_CONTAINER_CIDFILE:-}
if [[ -n $CIDFILE ]]; then
  [[ $CIDFILE == /* && ! -e $CIDFILE && -d $(dirname "$CIDFILE") ]] || {
    echo "RL2_CONTAINER_CIDFILE must be a new absolute path in an existing directory" >&2; exit 2;
  }
fi
# Ray appends ~58 bytes (session_<ts>/sockets/plasma_store) to its temp dir; AF_UNIX allows 107.
SHORT=$S/r-$(printf '%s' "$TAG" | sha256sum | cut -c1-8)
PLASMA=$RUN_ROOT/plasma
CFG=$RUN_ROOT/train-config.yaml
LOG=$RUN_ROOT/train.log
if [[ $FINAL == 1 ]]; then BASE_CFG=$RUN_ROOT/final-base-longrun.yaml
elif [[ $PRECISION == mxfp4 ]]; then BASE_CFG=$RUN_ROOT/base-mxfp4-6step.yaml; else BASE_CFG=$RUN_ROOT/base-bf16bf16-6step.yaml; fi
(( ${#SHORT} <= 40 )) || { echo "NO-GO Ray temp dir path too long: $SHORT" >&2; exit 3; }
echo "RAY_TEMP_DIR=$SHORT tag=$TAG"
[[ -d $RUN_ROOT ]] || { echo "run directory must be staged first: $RUN_ROOT" >&2; exit 3; }
[[ ! -e $SHORT ]] || { echo "refusing to reuse short TMPDIR $SHORT" >&2; exit 3; }
for prior in train.log train-config.yaml start-utc.txt end-utc.txt rl2-summary.json native-graph-window.txt native-graph-receipts.json \
  source-and-policy.sha256 budget.txt gpu-status-before.txt gpu-status-after.txt module-import-receipts.json paged-selfcheck-receipt.json \
  ckpt plasma tmp triton-cache flydsl-cache; do
  [[ ! -e $RUN_ROOT/$prior ]] || { echo "refusing to reuse output $RUN_ROOT/$prior" >&2; exit 3; }
done
if [[ $FINAL == 1 ]]; then
  for file in run_native_mxfp4_final3_rack65.sh rl2_make_final_config.py rl2_validate_final_config.py rl2_verify_kfd_receipt.py rl2_module_import_receipts.py rl2_summarize.py rl2_entry.sh rl2_budget.py final-base-longrun.yaml rl2_validate_native_graph_receipts.py overlay/lumenrl/engine/inference/atom_ray_server.py overlay/lumenrl/trainer/rl_trainer.py; do
    [[ -s $RUN_ROOT/$file ]] || { echo "staged FINAL file missing: $RUN_ROOT/$file" >&2; exit 3; }
  done
  [[ -s $RUN_ROOT/rl_compat/sitecustomize.py && -s $RUN_ROOT/rl_compat/rl2_graph_receipt.py ]] || {
    echo "staged FINAL compatibility shims missing" >&2; exit 3;
  }
  if [[ $NATIVE_MXFP4 == 1 ]]; then
    for file in \
      overlay/lumenrl/engine/inference/atom_ray_server.py \
      overlay/lumenrl/engine/inference/atom_patch/native_mxfp4_preflight.py \
      overlay/lumenrl/engine/inference/atom_patch/native_aiter_import_compat.py \
      overlay/lumenrl/engine/inference/atom_patch/refit_main.py \
      overlay/lumenrl/trainer/rl_trainer.py; do
      [[ -s $RUN_ROOT/$file ]] || { echo "staged native route file missing: $RUN_ROOT/$file" >&2; exit 3; }
    done
  fi
else
  for file in run_rl2step_rack65.sh rl2_make_config.py rl2_make_final_config.py rl2_summarize.py rl2_entry.sh rl2_budget.py make_empty_table.py base-mxfp4-6step.yaml base-bf16bf16-6step.yaml final-base-longrun.yaml; do
    [[ -s $RUN_ROOT/$file ]] || { echo "staged file missing: $RUN_ROOT/$file" >&2; exit 3; }
  done
fi
[[ -s $LUMENRL/rl_patch_boot/sitecustomize.py ]] || { echo "Lumen-RL checkout absent: $LUMENRL" >&2; exit 3; }
if [[ $GRAPH == 1 ]]; then
  [[ $PRECISION == mxfp4 ]] || { echo "C4 needs the MXFP4 aligned arm" >&2; exit 2; }
  [[ -s $LUMENRL/lumenrl/engine/inference/atom_patch/aligned_graph.py ]] || {
    echo "NO-GO C4 requested but $LUMENRL has no aligned_graph.py" >&2; exit 3;
  }
fi
[[ -s $SHM/xdapo1001103/train.jsonl && -s $SHM/xdapo1001103/aime.jsonl ]] || { echo "NO-GO dataset absent" >&2; exit 3; }
[[ -r $MAP && -r $BF16_POLICY ]] || { echo "GPU identity/BF16 policy absent" >&2; exit 3; }
[[ $(sha256sum "$D/ATOM-main-456ba2a/atom/config.py" | awk '{print $1}') == \
  aabbafb2e19f707a761eec3a1944aae9e936254d042f20db1820da84f035276b ]] || {
  echo "clean ATOM main checksum mismatch" >&2; exit 3;
}
[[ $(df -B1 --output=avail /dev/shm | tail -n 1 | tr -d ' ') -ge 107374182400 ]] || {
  echo "NO-GO /dev/shm free <100GiB" >&2; exit 3;
}
# The dashboard (8265) is not checked: with no explicit port Ray retries the next 50 ports.
for port in 6379 10001; do
  if ss -ltnH | awk -v suffix=":$port" '$4 ~ (suffix "$") { found=1 } END { exit !found }'; then
    echo "NO-GO Ray port already listening on the shared host network: $port" >&2; exit 3
  fi
done
if docker ps --format '{{.Names}}' | grep -E '^xdai-'; then
  echo "NO-GO another xdai container is running on this daemon" >&2; exit 3
fi

python3 - "$MAP" <<'PY'
import json, pathlib, sys
manifest = json.loads(pathlib.Path(sys.argv[1]).read_text())['physical']
assert set(manifest) == {str(i) for i in range(8)}
for i in range(8):
    entry = manifest[str(i)]
    device = pathlib.Path('/sys/class/drm') / entry['render'] / 'device'
    assert (pathlib.Path('/dev/dri') / entry['render']).is_char_device()
    unique = (device / 'unique_id').read_text().strip().lower()
    pci = device.resolve().name.upper()
    assert unique == entry['unique_id'] and pci == entry['pci'].upper(), (i, unique, pci)
    print(f"PHYSICAL_GPU{i} {entry['render']} UUID={unique} PCI={pci}")
PY
for render in "${RENDER[@]}"; do
  [[ -c /dev/dri/$render ]] || { echo "NO-GO missing /dev/dri/$render" >&2; exit 3; }
done
[[ -e /dev/kfd ]] || { echo "NO-GO /dev/kfd absent" >&2; exit 3; }
rocm-smi --showuse --showmeminfo vram > "$RUN_ROOT/gpu-status-before.txt"
python3 - "$RUN_ROOT/gpu-status-before.txt" <<'PY'
import re, sys
seen, busy = set(), []
for line in open(sys.argv[1]):
    match = re.search(r"GPU\[(\d+)\].*GPU use \(%\):\s*(\d+)", line)
    if match:
        gpu, use = int(match.group(1)), int(match.group(2))
        if gpu in range(8):
            seen.add(gpu)
            if use > 0:
                busy.append(f"GPU{gpu} use={use}%")
    match = re.search(r"GPU\[(\d+)\].*VRAM Total Used Memory \(B\):\s*(\d+)", line)
    if match and int(match.group(1)) in range(8):
        gpu, used = int(match.group(1)), int(match.group(2))
        if used > 1_000_000_000:
            busy.append(f"GPU{gpu} VRAM used={used} bytes")
if seen != set(range(8)):
    raise SystemExit(f"rocm-smi usage output did not cover GPUs 0..7: {sorted(seen)}")
if busy:
    raise SystemExit("NO-GO occupied GPU(s): " + "; ".join(busy))
print("rack65 physical GPUs 0-7 aggregate use/VRAM preflight: idle")
PY
docker image inspect "$IMAGE" >/dev/null
image_id=$(docker image inspect --format '{{.Id}}' "$IMAGE")
[[ $image_id == sha256:$IMAGE ]] || { echo "unexpected cached image: $image_id" >&2; exit 3; }

if [[ $FINAL == 1 ]]; then
  [[ $PRECISION == mxfp4 ]] && ARM=mxfp4 || ARM=bf16
  final_args=()
  for pattern in "${EXCLUDE_LAYERS[@]}"; do
    [[ $pattern =~ ^[A-Za-z0-9_.*?:\\^$-]+$ ]] || { echo "invalid RL2_EXCLUDE_LAYER item: $pattern" >&2; exit 2; }
    final_args+=(--exclude-layer "$pattern")
  done
  python3 "$RUN_ROOT/rl2_make_final_config.py" "$BASE_CFG" "$CFG" --arm "$ARM" --steps "$STEPS" \
    --checkpoint-dir "$RUN_ROOT/ckpt" --graph-max "$GRAPH_MAX" --reshard-after-forward "$RESHARD" \
    "${final_args[@]}" $( [[ $LONGRUN == 1 ]] && echo --long-run )
  python3 "$RUN_ROOT/rl2_validate_final_config.py" "$BASE_CFG" "$CFG" "$ARM" "$RUN_ROOT/ckpt" "$STEPS" "$GRAPH_MAX"
  DATA_VOLUMES=(-v "$DATA_DIR:/dataroot:ro")
  DATA_ENV=(-e DATA_ROOT=/dataroot)
else
  graph_args=()
  [[ $GRAPH == 1 ]] && graph_args=(--aligned-graph)
  if [[ -n ${RL2_GRAPH_MAX:-} && $PRECISION == bf16bf16 ]]; then
    graph_args=(--native-graph "$GRAPH_MAX")
    CANDIDATE_RECEIPT_OLD=1
  fi
  python3 "$RUN_ROOT/rl2_make_config.py" "$BASE_CFG" "$CFG" --steps "$STEPS" \
    --checkpoint-dir "$RUN_ROOT/ckpt" "${graph_args[@]}" --capture-max "$CAPTURE_MAX" \
    --reshard-after-forward "$RESHARD" --train-global-batch-size "$TRAIN_GBS" --max-token-len-per-gpu "$MAX_TOK" \
    "${SET_ARGS[@]}"
  DATA_VOLUMES=(-v "$HF_CACHE:/hf:ro" -v "$SHM/xdapo1001103:/data:ro")
  DATA_ENV=(-e "MODEL_PATH=$MODEL" -e TRAIN_FILE=/data/train.jsonl -e AIME_FILE=/data/aime.jsonl)
fi
if [[ ( $FINAL == 1 && $GRAPH_MAX != 0 ) || ${CANDIDATE_RECEIPT_OLD:-0} == 1 ]]; then
  CANDIDATE_RECEIPT=(-e RL2_GRAPH_RECEIPT=1)
  COMPAT_SHIMS=1
else
  CANDIDATE_RECEIPT=()
fi
ACTOR_ENV=()
[[ -n $ACTOR_HWQ ]] && ACTOR_ENV=(-e "LUMENRL_ACTOR_RUNTIME_ENV_JSON={\"GPU_MAX_HW_QUEUES\":\"$ACTOR_HWQ\"}")
read -r AUTO_TIMEOUT ACTOR_TIMEOUT STALL_S < <(python3 "$RUN_ROOT/rl2_budget.py" "$CFG" --precision "$PRECISION")
[[ $TIMEOUT_S == auto ]] && TIMEOUT_S=$AUTO_TIMEOUT
echo "$TIMEOUT_S $ACTOR_TIMEOUT $STALL_S" > "$RUN_ROOT/budget.txt"
echo "TIMEOUT_S=$TIMEOUT_S ACTOR_UPDATE_TIMEOUT_S=$ACTOR_TIMEOUT WATCHDOG_STALL_S=$STALL_S"

NATIVE_OVERLAY_VOLUMES=(
  -v "$RUN_ROOT/overlay/lumenrl/engine/inference/atom_ray_server.py:$LUMENRL/lumenrl/engine/inference/atom_ray_server.py:ro"
  -v "$RUN_ROOT/overlay/lumenrl/trainer/rl_trainer.py:$LUMENRL/lumenrl/trainer/rl_trainer.py:ro"
)
if [[ $PRECISION == mxfp4 && $NATIVE_MXFP4 == 1 ]]; then
  QUALIFIED_ATTENTION_VOLUMES=()
  PRECISION_VOLUMES=()
  PRECISION_ENV=(
    -e LUMEN_ATOM_CLEAN_MAIN_RECIPE=0
    -e LUMEN_ATOM_RL_PATCH=1 -e LUMEN_ATOM_MXFP4_2D=1 -e LUMEN_ATOM_MAIN_AITER_COMPAT=0
    -e LUMENRL_ATOM_OP_ALIGNMENT=0
    -e ATOM_FORCE_ATTN_TRITON=0 -e ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM=1
    -e LUMEN_FAST_QUANT_DISPATCH=1 -e LUMEN_ATOM_MAIN_LIFECYCLE=1
    -e LUMEN_ATOM_NATIVE_MXFP4_GRAPH=1
  )
  NATIVE_OVERLAY_VOLUMES=(
    -v "$RUN_ROOT/overlay/lumenrl/engine/inference/atom_ray_server.py:$LUMENRL/lumenrl/engine/inference/atom_ray_server.py:ro"
    -v "$RUN_ROOT/overlay/lumenrl/engine/inference/atom_patch/native_mxfp4_preflight.py:$LUMENRL/lumenrl/engine/inference/atom_patch/native_mxfp4_preflight.py:ro"
    -v "$RUN_ROOT/overlay/lumenrl/engine/inference/atom_patch/native_aiter_import_compat.py:$LUMENRL/lumenrl/engine/inference/atom_patch/native_aiter_import_compat.py:ro"
    -v "$RUN_ROOT/overlay/lumenrl/engine/inference/atom_patch/refit_main.py:$LUMENRL/lumenrl/engine/inference/atom_patch/refit_main.py:ro"
    -v "$RUN_ROOT/overlay/lumenrl/trainer/rl_trainer.py:$LUMENRL/lumenrl/trainer/rl_trainer.py:ro"
  )
elif [[ $PRECISION == mxfp4 ]]; then
  QUALIFIED_ATTENTION_VOLUMES=(
    -v "$RUN_ROOT/qualified_attention/aiter_mha.py:/app/aiter-test/aiter/ops/triton/attention/mha.py:ro"
    -v "$RUN_ROOT/qualified_attention/aligned_paged_attention.py:$LUMENRL/lumenrl/engine/inference/atom_patch/aligned_paged_attention.py:ro"
  )
  PRECISION_VOLUMES=(-v "$POLICY:/policy/attention.json:ro")
  PRECISION_ENV=(
    -e LUMEN_ATOM_CLEAN_MAIN_RECIPE=1
    -e LUMEN_ATOM_RL_PATCH=1 -e LUMEN_ATOM_MXFP4_2D=1 -e LUMEN_ATOM_MAIN_AITER_COMPAT=1
    -e LUMENRL_ATOM_OP_ALIGNMENT=1 -e LUMENRL_ATOM_TRUE_VOCAB_SIZE=151669
    -e ATOM_FORCE_ATTN_TRITON=1 -e ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM=1
    -e LUMENRL_ATOM_ATTENTION_CONFIG=/policy/attention.json
    -e LUMENRL_ATOM_ATTENTION_CONFIG_SHA256=9c281cef587a6f7f783abb30814b9d3da8bac210949b932553118062f447cf47
    -e LUMEN_FAST_QUANT_DISPATCH=1
  )
else
  QUALIFIED_ATTENTION_VOLUMES=()
  PRECISION_VOLUMES=()
  # The clean-main recipe switch selects the MXFP4 aligned recipe; with it on, preflight demands op alignment.
  PRECISION_ENV=(
    -e LUMEN_ATOM_CLEAN_MAIN_RECIPE=0
    -e LUMEN_ATOM_RL_PATCH=1 -e LUMEN_ATOM_MXFP4_2D=0 -e LUMEN_ATOM_MAIN_AITER_COMPAT=0
    -e LUMENRL_ATOM_OP_ALIGNMENT=0 -e ATOM_FORCE_ATTN_TRITON=0
    -e ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM=0 -e LUMEN_FAST_QUANT_DISPATCH=0
  )
fi
CANDIDATE_ENV=(-e "ATOM_ALIGNED_KV_PACK=$C1" -e "LUMEN_ATOM_ALIGNED_GRAPH=$GRAPH")
for kv in "${EXTRA[@]}"; do CANDIDATE_ENV+=(-e "$kv"); done
if [[ $STATIC == 1 ]]; then
  CANDIDATE_ENV+=(
    -e RL2_STATIC_DISPATCH=1 -e LUMEN_MXFP4_STATIC_DISPATCH=1 -e LUMEN_MXFP4_FLYDSL=1
    -e "LUMEN_MXFP4_STATIC_DISPATCH_TABLE=$RUN_ROOT/static-dispatch/table.json"
    -e "LUMEN_MXFP4_STATIC_DISPATCH_LOG_DIR=$RUN_ROOT/static-dispatch/audit"
  )
fi

{
  echo "precision=$PRECISION steps=$STEPS lumenrl=$LUMENRL_NAME c1=$C1 aligned_graph=$GRAPH extra=${RL2_EXTRA_ENV:-} actor_profile_call=${RL2_ACTOR_PROFILE_CALL:-} runtime_src=$RUNTIME_SRC static_dispatch=$STATIC capture_max=$CAPTURE_MAX reshard_after_forward=$RESHARD train_global_batch_size=$TRAIN_GBS triton_cache_seed=${CACHE_SEED:-none} max_token_len_per_gpu=$MAX_TOK sets=${RL2_SET:-none} timeout_s=$TIMEOUT_S actor_update_timeout_s=$ACTOR_TIMEOUT final=$FINAL graph_max=$GRAPH_MAX actor_hwq=${ACTOR_HWQ:-none}"
  if [[ $FINAL == 1 ]]; then
    common_hashes=(
      "$D/ATOM-main-456ba2a/atom/config.py" "$MAP" "$BF16_POLICY" "$CFG" "$BASE_CFG"
      "$RUN_ROOT/run_native_mxfp4_final3_rack65.sh" "$RUN_ROOT/rl2_make_final_config.py"
      "$RUN_ROOT/rl2_validate_final_config.py" "$RUN_ROOT/rl2_verify_kfd_receipt.py"
      "$RUN_ROOT/rl2_module_import_receipts.py" "$RUN_ROOT/rl2_summarize.py"
      "$RUN_ROOT/rl2_entry.sh" "$RUN_ROOT/rl2_budget.py" "$RUN_ROOT/rl2_validate_native_graph_receipts.py"
      "$RUN_ROOT/overlay/lumenrl/engine/inference/atom_ray_server.py" "$RUN_ROOT/overlay/lumenrl/trainer/rl_trainer.py"
      "$RUN_ROOT"/rl_compat/*.py "$SHM/xdapo1001103/train.jsonl"
      "$RUNTIME_SRC"/lumen/ops/quantize/*.py "$RUNTIME_SRC/lumen/kernels/mxfp4.py"
    )
    if [[ $NATIVE_MXFP4 == 1 ]]; then
      sha256sum "${common_hashes[@]}" \
        "$RUN_ROOT/overlay/lumenrl/engine/inference/atom_patch/native_mxfp4_preflight.py" \
        "$RUN_ROOT/overlay/lumenrl/engine/inference/atom_patch/native_aiter_import_compat.py" \
        "$RUN_ROOT/overlay/lumenrl/engine/inference/atom_patch/refit_main.py"
    else
      sha256sum "${common_hashes[@]}"
    fi
  else
      sha256sum "$D/ATOM-main-456ba2a/atom/config.py" "$MAP" "$BF16_POLICY" "$CFG" "$BASE_CFG" \
      "$RUN_ROOT/run_rl2step_rack65.sh" "$RUN_ROOT/rl2_make_config.py" "$RUN_ROOT/rl2_summarize.py" \
      "$RUN_ROOT/rl2_entry.sh" "$RUN_ROOT/make_empty_table.py" "$RUN_ROOT"/rl_compat/*.py \
      "$SHM/xdapo1001103/train.jsonl" "$RUNTIME_SRC"/lumen/ops/quantize/*.py "$RUNTIME_SRC/lumen/kernels/mxfp4.py"
  fi
  echo "$(cd "$LUMENRL" && find lumenrl rl_patch_boot -type f -name '*.py' | sort | xargs sha256sum | sha256sum | awk '{print $1}')  $LUMENRL_NAME-python-manifest"
} > "$RUN_ROOT/source-and-policy.sha256"
date -u +"%FT%TZ" > "$RUN_ROOT/start-utc.txt"
echo "$KFD_GATE_STATUS" > "$RUN_ROOT/kfd-preflight-gate.txt"
mkdir -m 700 "$SHORT"
mkdir -p "$PLASMA" "$RUN_ROOT/tmp/hf" "$RUN_ROOT/tmp/weights" "$RUN_ROOT/triton-cache"
if [[ -n $CACHE_SEED ]]; then
  cp -a "$H/results/rl2-$CACHE_SEED-rack65/triton-cache/." "$RUN_ROOT/triton-cache/"
  echo "TRITON_CACHE_SEEDED from=$CACHE_SEED entries=$(find "$RUN_ROOT/triton-cache" -mindepth 1 -maxdepth 1 | wc -l)" | tee "$RUN_ROOT/triton-cache-seed.txt"
fi
echo "RUN_ROOT=$RUN_ROOT"
echo "CONTAINER=$NAME physical=0..7 image=$image_id precision=$PRECISION c1=$C1 aligned_graph=$GRAPH lumenrl=$LUMENRL_NAME"

P="$LUMENRL/rl_patch_boot:$LUMENRL:$D/ATOM-main-456ba2a:/runtime/src:/work/deps:/workspace/runtime-deps:/workspace/python-deps"
COMPAT_ENV=()
PROFILE_CALL=${RL2_ACTOR_PROFILE_CALL:-}
[[ -z $PROFILE_CALL || $PROFILE_CALL =~ ^[1-9][0-9]*$ ]] || { echo "RL2_ACTOR_PROFILE_CALL must be a positive integer" >&2; exit 2; }
if [[ $PRECISION == bf16bf16 || -n $PROFILE_CALL || $COMPAT_SHIMS == 1 ]]; then
  # Chain the RL2 shim before Lumen-RL's rl_patch_boot. BF16: the image's AITER lacks
  # pa_decode_gluon_supports_arch (clean ATOM main imports it) and Lumen-RL's compat refuses
  # non-aligned mode. Profile: wrap one actor update_policy call in torch.profiler.
  [[ -s $RUN_ROOT/rl_compat/sitecustomize.py ]] || { echo "staged rl_compat shim missing" >&2; exit 3; }
  P="$RUN_ROOT/rl_compat:$P"
  COMPAT_ENV=(-e "LUMEN_ATOM_RL_PATCH_BOOT_SITE=$LUMENRL/rl_patch_boot/sitecustomize.py")
  [[ $PRECISION == bf16bf16 ]] && COMPAT_ENV+=(-e RL2_BF16_GLUON_PREDICATE=1)
  [[ -n $PROFILE_CALL ]] && COMPAT_ENV+=(-e "RL2_ACTOR_PROFILE_CALL=$PROFILE_CALL" -e "RL2_ACTOR_PROFILE_DIR=$RUN_ROOT/actor-profile")
fi
echo "RL2_START $(date -u +%FT%TZ)"
set +e
CIDFILE_ARGS=()
[[ -z $CIDFILE ]] || CIDFILE_ARGS=(--cidfile "$CIDFILE")
docker run --rm --name "$NAME" "${CIDFILE_ARGS[@]}" --label owner=xdai --network host \
  --workdir "$RUN_ROOT" \
  --ipc private --shm-size 8g --security-opt label=disable \
  --device=/dev/kfd \
  --device=/dev/dri/renderD136 --device=/dev/dri/renderD152 \
  --device=/dev/dri/renderD144 --device=/dev/dri/renderD128 \
  --device=/dev/dri/renderD168 --device=/dev/dri/renderD184 \
  --device=/dev/dri/renderD176 --device=/dev/dri/renderD160 \
  -v "$D/ATOM-main-456ba2a:$D/ATOM-main-456ba2a:ro" \
  -v "$LUMENRL:$LUMENRL:ro" \
  "${NATIVE_OVERLAY_VOLUMES[@]}" \
  "${QUALIFIED_ATTENTION_VOLUMES[@]}" \
  -v "$RUN_ROOT:$RUN_ROOT:rw" -v "$MAP:$MAP:ro" -v "$SHORT:$SHORT:rw" \
  "${DATA_VOLUMES[@]}" \
  -v "$RUNTIME_SRC:/runtime/src:ro" \
  -v "$BF16_POLICY:/runtime/atom-bf16-policy.json:ro" \
  "${PRECISION_VOLUMES[@]}" \
  -v "$PROTO/container-work/deps:/work/deps:ro" \
  -v "$PROTO/runtime-deps:/workspace/runtime-deps:ro" \
  -v "$PROTO/python-deps:/workspace/python-deps:ro" \
  -e WANDB_MODE=disabled -e WANDB_DISABLED=true -e SWANLAB_MODE=disabled \
  -e "PYTHONPATH=$P" -e PYTHONDONTWRITEBYTECODE=1 -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e "RL2_EXPECTED_LUMENRL_ROOT=$LUMENRL" -e "RL2_EXPECTED_ATOM_ROOT=$D/ATOM-main-456ba2a" \
  -e RL2_EXPECTED_LUMEN_ROOT=/runtime/src -e RL2_EXPECTED_AITER_ROOT=/app/aiter-test \
  -e "RL2_IMPORT_RECEIPT_OUTPUT=$RUN_ROOT/module-import-receipts.json" \
  -e "RL2_GRAPH_WINDOW_FILE=$RUN_ROOT/native-graph-window.txt" \
  "${DATA_ENV[@]}" "${ACTOR_ENV[@]}" "${CANDIDATE_RECEIPT[@]}" \
  -e "LUMEN_ATOM_MAIN_ROOT=$D/ATOM-main-456ba2a" \
  -e LUMEN_ATOM_MAIN_LIFECYCLE=1 \
  "${PRECISION_ENV[@]}" "${CANDIDATE_ENV[@]}" "${COMPAT_ENV[@]}" \
  -e ATOM_USE_MODEL_SENSITIVE_RMSNORM=1 -e ATOM_DECODE_PROFILE=0 \
  -e LUMEN_ATOM_BF16_POLICY=/runtime/atom-bf16-policy.json \
  -e "LUMENRL_SMCI_GPU_IDENTITY_MANIFEST=$MAP" \
  -e LUMENRL_REFIT_AUDIT_NAME=model.layers.0.self_attn.qkv_proj.weight \
  -e "LUMENRL_RAY_PLASMA_DIRECTORY=$PLASMA" -e LUMENRL_RAY_OBJECT_STORE_MIB=32768 \
  -e "LUMENRL_RAY_PRIVATE_TEMP_DIR=$SHORT" -e "RAY_TMPDIR=$SHORT" -e "TMPDIR=$SHORT" \
  -e "TRITON_CACHE_DIR=$RUN_ROOT/triton-cache" -e "FLYDSL_RUNTIME_CACHE_DIR=$RUN_ROOT/flydsl-cache" -e "HF_HOME=$RUN_ROOT/tmp/hf" \
  -e "LUMENRL_WEIGHT_SYNC_DIR=$RUN_ROOT/tmp/weights" -e "LUMENRL_ROLLOUT_WEIGHT_SYNC_DIR=$RUN_ROOT/tmp/weights" \
  -e RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE=1 -e RAY_USAGE_STATS_ENABLED=0 -e RAY_DEDUP_LOGS=0 \
  -e HF_HUB_OFFLINE=1 -e AITER_LOG_LEVEL=WARNING -e OMP_NUM_THREADS=1 \
  -e LUMEN_DISABLE_HF_ATTN_PATCH=1 -e LUMEN_MXFP4_ASM=0 -e LUMEN_MXFP4_PRESHUFFLE=0 \
  -e LUMEN_MXFP4_AUTOTUNE=0 -e LUMEN_MXFP4_DGRAD_HADAMARD=0 \
  -e "LUMENRL_ACTOR_UPDATE_TIMEOUT_S=$ACTOR_TIMEOUT" -e "RL2_TIMEOUT_S=$TIMEOUT_S" \
  --entrypoint /usr/bin/env "$IMAGE" \
  -u CUDA_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES \
  -u RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES \
  -u RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES \
  -u RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES \
  "RL2_RUN_ROOT=$RUN_ROOT" "RL2_CFG=$CFG" \
  /bin/bash "$RUN_ROOT/rl2_entry.sh" > "$LOG" 2>&1 &
RUN_PID=$!

wait_for_bf16_rollout_receipt() {
  local deadline=$((SECONDS + 900))
  while (( SECONDS < deadline )); do
    local server_rows bad_rows ready_ranks
    server_rows="$(grep -aE 'ATOMRayServer\[[0-7]\].*online_quant=' "$LOG" || true)"
    if [[ -n $server_rows ]]; then
      bad_rows="$(printf '%s\n' "$server_rows" | grep -vc 'online_quant=None' || true)"
      if [[ ${bad_rows:-0} -gt 0 ]]; then
        echo 'NO-GO BF16/BF16 run reported non-null online_quant' >&2
        return 1
      fi
      ready_ranks="$(printf '%s\n' "$server_rows" | sed -nE 's/.*ATOMRayServer\[([0-7])\].*online_quant=None.*/\1/p' | sort -u | wc -l)"
      if [[ $ready_ranks -eq 8 ]]; then
        echo 'BF16_BF16_ONLINE_QUANT_RECEIPTS=8/8'
        return 0
      fi
    fi
    if ! kill -0 "$RUN_PID" 2>/dev/null; then
      echo 'NO-GO BF16/BF16 process ended before all online_quant receipts' >&2
      return 1
    fi
    sleep 2
  done
  echo 'NO-GO timed out waiting for eight online_quant=None receipts' >&2
  return 1
}
if [[ $PRECISION == bf16bf16 ]] && ! wait_for_bf16_rollout_receipt; then
  docker stop --time 60 "$NAME" >/dev/null 2>&1 || true
  wait "$RUN_PID" 2>/dev/null || true
  exit 76
fi
tail --pid="$RUN_PID" -n 0 -F "$LOG" 2>/dev/null | \
  grep --line-buffered -aE 'FINAL_DIFF|RL2_GRAPH_REPLAY progress pid=[0-9]+ total=1 |RL2_STATIC_DISPATCH_STATE|RL2_JITFIX_INSTALLED|RL2_FSDP_PREFETCH_INSTALLED|LUMEN_ALIGNED_PAGED_SELFCHECK|RL2_MODULE_IMPORT_RECEIPTS|NO-GO|RLTrainer.setup|colocation infos|clean_main_weight_sync|no-eager rollout|Capturing|AlignedGraphError|AsyncLLMEngine ready|callbacks: step=|LumenRL finished|Training failed|Traceback|RuntimeError|ValueError|No space left|RayTaskError' | cut -c1-600 || true
wait "$RUN_PID"
RC=$?
set -e
rocm-smi --showuse --showmeminfo vram > "$RUN_ROOT/gpu-status-after.txt"
date -u +"%FT%TZ" > "$RUN_ROOT/end-utc.txt"
echo "DOCKER_EXIT=$RC RUN_ROOT=$RUN_ROOT"
if (( RC == 0 )); then
  if ! python3 "$RUN_ROOT/rl2_summarize.py" "$LOG" --steps "$STEPS" --output "$RUN_ROOT/rl2-summary.json"; then
    RC=78
    echo "RL2_VALIDATION_FAILED log=$LOG"
  fi
fi
if (( RC == 0 )) && [[ $FINAL == 1 ]]; then
  graph_args=("$LOG" --output "$RUN_ROOT/native-graph-receipts.json")
  [[ $NATIVE_MXFP4 == 0 ]] || graph_args+=(--native-mxfp4)
  if ! python3 "$RUN_ROOT/rl2_validate_native_graph_receipts.py" "${graph_args[@]}"; then
    RC=78
    echo "RL2_NATIVE_GRAPH_RECEIPT_VALIDATION_FAILED log=$LOG"
  fi
fi
if (( RC == 0 )) && [[ $FINAL == 1 && $PRECISION == mxfp4 && $NATIVE_MXFP4 == 0 ]]; then
  if ! python3 "$RUN_ROOT/rl2_validate_paged_receipt.py" "$LOG" "$RUN_ROOT/paged-selfcheck-receipt.json"; then
    RC=78
    echo "RL2_PAGED_SELFCHECK_VALIDATION_FAILED log=$LOG"
  fi
fi
echo "RL2_END $(date -u +%FT%TZ) rc=$RC"
exit "$RC"
