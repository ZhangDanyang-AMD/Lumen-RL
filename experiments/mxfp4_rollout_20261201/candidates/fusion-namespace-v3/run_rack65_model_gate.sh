#!/usr/bin/env bash
# Local package only until explicitly staged on Rack65. Running this wrapper
# performs one isolated real-model integration gate; it never starts training.
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1

S=/dev/shm/xdai-rack65-20261124
H=$S/atom-main-migration-20261118
D=$H/code
IMAGE=sha256:7e88217bda74072f418157e6f637726030df36537a81209c26b6691971a0b888
LOCK=$S/.rl-perf.lock
NATIVE_SOURCE_ROOT=$H/results/rl2-native7e-mx-final3-20261129-v2-rack65
ATOM=$D/ATOM-main-456ba2a
LUMENRL=$D/Lumen-RL-final
MODEL=$S/data/models/Qwen3-8B-Base
GPU_MAP=$H/configs/rack65-physical-gpu-map.json
GPU_UUID=32a6661453f47532
GPU_PCI=0000:75:00.0
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PACKAGE_ROOT=$SCRIPT_DIR

[[ $# == 2 ]] || { echo 'usage: run_rack65_model_gate.sh TAG MODE' >&2; exit 2; }
TAG=$1
RUN_MODE=$2
case "$RUN_MODE" in
  baseline) FUSION=0; OBSERVER=0 ;;
  fusion) FUSION=1; OBSERVER=0 ;;
  verify) FUSION=1; OBSERVER=1 ;;
  *) echo 'invalid MODE' >&2; exit 2 ;;
esac
ARM=B1
PRECISION=mxfp4
MX=1
BF_PREDICATE=0
export NATIVE_MXFP4_FIXED_WORKLOAD_ARM="$ARM" NATIVE_PRECISION_PAIR_PRECISION="$PRECISION"
export M64_FUSION_RUN_MODE="$RUN_MODE" M64_FUSION_ENABLED="$FUSION" M64_FUSION_OBSERVER="$OBSERVER"
[[ $TAG =~ ^[A-Za-z0-9_-]{1,48}$ ]] || { echo 'invalid TAG' >&2; exit 2; }
[[ $(id -un) == amd ]] || { echo 'NO-GO run as the approved Rack65 account amd' >&2; exit 3; }
[[ -z ${RACK65_SKIP_EXTERNAL_KFD_PREFLIGHT_BY_USER_DECISION:-} ]] || {
  echo 'NO-GO KFD preflight skip is forbidden for the real-model gate' >&2; exit 3;
}
case "$PACKAGE_ROOT" in "$S"/*) ;; *) echo 'NO-GO stage this package below Rack65 /dev/shm' >&2; exit 3 ;; esac
[[ -s $PACKAGE_ROOT/SHA256SUMS.txt ]] || { echo 'NO-GO frozen package checksum file missing' >&2; exit 3; }
(cd "$PACKAGE_ROOT" && sha256sum --strict -c SHA256SUMS.txt) > /dev/null
python3 "$PACKAGE_ROOT/verify_payload.py" --root "$PACKAGE_ROOT" > /dev/null

for path in "$NATIVE_SOURCE_ROOT" "$ATOM" "$LUMENRL" "$MODEL" "$GPU_MAP"; do
  [[ -e $path ]] || { echo "NO-GO required target path is missing: $path" >&2; exit 3; }
done
check_sha() {
  local path=$1 expected=$2 actual
  actual=$(sha256sum -- "$path" | awk '{print $1}') || return 1
  [[ $actual == "$expected" ]] || {
    echo "NO-GO target source hash drift: $path expected=$expected actual=$actual" >&2
    return 1
  }
}
check_sha "$NATIVE_SOURCE_ROOT/final-base-longrun.yaml" cd9b31f822b06c47535fcf9fb33bb98cbce103316f6278fb144a5681ea28722c
check_sha "$NATIVE_SOURCE_ROOT/rl2_make_final_config.py" e28a1e52016d0efbbb2756a06b8b417eea7c485cfba5bad92246311163fecf81
check_sha "$NATIVE_SOURCE_ROOT/rl_compat/sitecustomize.py" 7058e36da727515f33e0cfffe7709a93a2de3532b42562f5a15ae94680f75ec6
check_sha "$LUMENRL/rl_patch_boot/sitecustomize.py" 5566ba81b9f3cb3559ea2031b9c0440d065dc2ef06365e41468a0a909057c9de
check_sha "$NATIVE_SOURCE_ROOT/merged-atom-patch/native_aiter_import_compat.py" d0219eebf820bed452e97d100cc876446d061044ec28a371cd2a9da93b9053e4
check_sha "$MODEL/config.json" 3bd01d7ad7a2e203ecbbe84e24087a51c6d2a108ee4bcc42d0016bf49564983a
check_sha "/dev/shm/xdai-rack65-20261124/formal-rmsnorm-source-20261128/aiter/ops/rmsnorm.py" e8631bf86d90f146fe70e8212a5a16757e3fb48c2f28b8566354fbf87c8a0cd4
check_sha "/dev/shm/xdai-rack65-20261124/public-opus-qualification-v1-inputs-c92fdaf9/candidate-v2/candidate/aiter/ops/triton/quant/fused_mxfp4_quant.py" 40c771d7119dda9cea76e6d78137f6f0ed2d16eec33edfb2bf0f41c4905c1b4a
check_sha "/dev/shm/xdai-rack65-20261124/public-opus-qualification-v1-inputs-c92fdaf9/candidate-v2/candidate/aiter/ops/triton/_triton_kernels/quant/fused_mxfp4_quant.py" 401f0c0dea9a6ccb9fac62f5965c0c48a1e3c76f2589ce3befd221ddbd5486ed

export DOCKER_HOST=unix:///var/run/docker.sock
unset DOCKER_CONTEXT
IMAGE_ACTUAL=$(timeout --signal=TERM --kill-after=5s 30s docker image inspect --format '{{.Id}}' "$IMAGE") || {
  echo 'NO-GO pinned 7e image is unavailable locally' >&2; exit 20;
}
[[ $IMAGE_ACTUAL == "$IMAGE" ]] || { echo 'NO-GO local image id differs from pin' >&2; exit 20; }

RUN_ROOT=$H/results/m64-fusion-model-v2-$TAG-rack65
[[ -d $H/results ]] || { echo 'NO-GO target results root is unavailable' >&2; exit 3; }
AVAILABLE_KIB=$(df -Pk -- "$H/results" | awk 'NR==2 {print $4}')
[[ $AVAILABLE_KIB =~ ^[0-9]+$ && $AVAILABLE_KIB -ge 4194304 ]] || {
  echo "NO-GO less than 4 GiB free (available_kib=${AVAILABLE_KIB:-unknown})" >&2; exit 3;
}
exec 9>>"$LOCK"
flock -n 9 || { echo 'NO-GO shared rack65 performance lock is held' >&2; exit 19; }
mkdir -m 700 -- "$RUN_ROOT" || { echo 'NO-GO run root already exists; select a new TAG' >&2; exit 3; }
mkdir -m 700 -- "$RUN_ROOT/gates" "$RUN_ROOT/tmp" "$RUN_ROOT/home" "$RUN_ROOT/cache"
mkdir -m 700 -- "$RUN_ROOT/cache/xdg" "$RUN_ROOT/cache/triton" "$RUN_ROOT/cache/aiter-jit" \
  "$RUN_ROOT/cache/torch-extensions" "$RUN_ROOT/cache/torchinductor" "$RUN_ROOT/tmp/ray" "$RUN_ROOT/plasma"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
GATE=$RUN_ROOT/gates/$STAMP-$$
mkdir -m 700 -- "$GATE" "$GATE/kfd-tmp" "$GATE/model-mount-tmp"
EXPECTED_HOST=$(hostname -f)
GPU_DEV_GID=$(stat -c %g /dev/kfd)
[[ -c /dev/kfd ]] || { echo 'NO-GO host /dev/kfd character device is unavailable' >&2; exit 3; }

PHASE=locked
CLOCK_PID=
CLOCK_STOPPED=0
GPU_TOUCHED=0
POST_IDLE_DONE=0
POST_IDLE_RC=-1
declare -a CIDFILES=() EXPECTATIONS=()

idle_samples() {
  local phase=$1 sample rc=0
  local -a paths=()
  for sample in 1 2 3; do
    timeout --signal=TERM --kill-after=5s 20s rocm-smi --showuse --showmeminfo vram \
      > "$GATE/idle-$phase-$sample.txt" 2>&1 || return 21
    python3 "$PACKAGE_ROOT/parse_idle_snapshot.py" \
      --input "$GATE/idle-$phase-$sample.txt" --output "$GATE/idle-$phase-$sample.json" > /dev/null || rc=21
    paths+=("$GATE/idle-$phase-$sample.json")
    [[ $sample == 3 ]] || sleep 5
  done
  python3 "$PACKAGE_ROOT/evaluate_idle_series.py" \
    --output "$GATE/idle-$phase-series.json" "${paths[@]}" > /dev/null || rc=21
  return "$rc"
}

write_expectation() {
  local kind=$1 path=$2 name=$3 cidfile=$4
  python3 - "$kind" "$path" "$name" "$TAG" "$PACKAGE_ROOT" "$RUN_ROOT" \
    "$NATIVE_SOURCE_ROOT" "$ATOM" "$LUMENRL" "$MODEL" "$GPU_MAP" "$EXPECTED_HOST" "$cidfile" <<'PY'
import json, os, sys
from pathlib import Path
kind, output, name, tag, package, run_root, native_source, atom, lumenrl, model, gpu_map, host, cidfile = sys.argv[1:]
ro=lambda source,destination:{"source":str(Path(source).resolve()),"destination":destination,"read_only":True}
rw=lambda source,destination:{"source":str(Path(source).resolve()),"destination":destination,"read_only":False}
if kind == "model-source-verifier":
    row=dict(image_id="sha256:7e88217bda74072f418157e6f637726030df36537a81209c26b6691971a0b888",
      name=name,run_tag=tag,purpose="native-caller-model-source-verifier",
      expected_mounts=[ro(model,"/model")],expected_env={},expected_devices=[],
      expected_command=["-c","pass"],model_source={"source_host_path":str(Path(model).resolve()),
      "container_path":"/model","config_path":str(Path(model,"config.json").resolve())})
elif kind == "kfd":
    row=dict(image_id="sha256:7e88217bda74072f418157e6f637726030df36537a81209c26b6691971a0b888",
      name=name,run_tag=tag,purpose="native-caller-model-gate-kfd",
      expected_mounts=[ro(package,"/diagnostic"),rw(Path(cidfile).parent/"kfd-tmp","/tmp")],
      expected_env={"CBP_HOST":host,"CBP_IMAGE":"sha256:7e88217bda74072f418157e6f637726030df36537a81209c26b6691971a0b888",
        "CBP_HOST_KFD_NODE_VERIFIED":"1",
        "HOME":"/tmp","TMPDIR":"/tmp","XDG_CACHE_HOME":"/tmp/cache","PYTHONDONTWRITEBYTECODE":"1"},
      expected_devices=["/dev/kfd"]+[f"/dev/dri/renderD{x}" for x in (136,152,144,128,168,184,176,160)],
      expected_command=["-m","kfd_preflight","--host",host,"--image","sha256:7e88217bda74072f418157e6f637726030df36537a81209c26b6691971a0b888","--output","/tmp/kfd-preflight.json"])
elif kind == "model-gate":
    g="/diagnostic/model_gate"; c="/diagnostic/candidate"; a="/runtime/atom"; l="/runtime/lumenrl"
    source="/native-source"; receipt="/evidence/model-source-mount.json"
    mounts=[ro(package,"/diagnostic"),ro(native_source,source),ro(atom,a),ro(lumenrl,l),
      ro(Path(native_source,"merged-atom-patch"),f"{l}/lumenrl/engine/inference/atom_patch"),
      ro(Path(native_source,"overlay/lumenrl/engine/inference/atom_ray_server.py"),f"{l}/lumenrl/engine/inference/atom_ray_server.py"),
      ro(model,"/model"),ro(Path(run_root,"model-source-mount.json"),receipt),
      ro(gpu_map,"/gpu-map.json"),rw(run_root,"/cbp")]
    mounts += [ro(Path(package,"fusion/quant_main.py"),f"{l}/lumenrl/engine/inference/atom_patch/quant_main.py")]
    mounts.append(ro('/dev/shm/xdai-rack65-20261124/formal-rmsnorm-source-20261128/aiter/ops/rmsnorm.py','/app/aiter-test/aiter/ops/rmsnorm.py'))
    mounts.append(ro('/dev/shm/xdai-rack65-20261124/public-opus-qualification-v1-inputs-c92fdaf9/candidate-v2/candidate/aiter/ops/triton/quant/fused_mxfp4_quant.py','/app/aiter-test/aiter/ops/triton/quant/fused_mxfp4_quant.py'))
    mounts.append(ro('/dev/shm/xdai-rack65-20261124/public-opus-qualification-v1-inputs-c92fdaf9/candidate-v2/candidate/aiter/ops/triton/_triton_kernels/quant/fused_mxfp4_quant.py','/app/aiter-test/aiter/ops/triton/_triton_kernels/quant/fused_mxfp4_quant.py'))
    py="/diagnostic/fusion-startup:/diagnostic/native-precision-pair-v1:/diagnostic/model_gate:/diagnostic/candidate:/native-source/rl_compat:/runtime/lumenrl/rl_patch_boot:/runtime/lumenrl:/runtime/atom:/app/aiter-test"
    env={
      "NATIVE_MXFP4_MODEL_GATE_ROOT":g,"NATIVE_MXFP4_CALLER_ROOT":c,
      "NATIVE_MXFP4_MODEL_GATE_IMAGE_ID":"sha256:7e88217bda74072f418157e6f637726030df36537a81209c26b6691971a0b888",
      "NATIVE_MXFP4_MODEL_SOURCE_RECEIPT":receipt,"NATIVE_MXFP4_MODEL_GATE_EVENTS":"/cbp/model-gate-events.jsonl",
      "NATIVE_MXFP4_MODEL_GATE_PHASE_FILE":"/cbp/model-gate-phase.txt","NATIVE_MXFP4_MODEL_GATE_OUTPUT":"/cbp/model-gate-result.json",
      "LUMEN_ATOM_NATIVE_CALLER_BASE_SITECUSTOMIZE":"/native-source/rl_compat/sitecustomize.py",
      "LUMEN_ATOM_RL_PATCH_BOOT_SITE":f"{l}/rl_patch_boot/sitecustomize.py",
      "LUMEN_ATOM_MAIN_ROOT":a,"LUMENRL_ROOT":l,"RL2_EXPECTED_AITER_ROOT":"/app/aiter-test",
      "NATIVE_MXFP4_NATIVE_SOURCE_ROOT":source,"NATIVE_MXFP4_FINAL_BASE_CONFIG":f"{source}/final-base-longrun.yaml",
      "NATIVE_MXFP4_FINAL_CONFIG_GENERATOR":f"{source}/rl2_make_final_config.py",
      "LUMENRL_SMCI_GPU_IDENTITY_MANIFEST":"/gpu-map.json","LUMENRL_EXPECTED_GPU_UUID":"32a6661453f47532",
      "LUMENRL_EXPECTED_GPU_PCI":"0000:75:00.0","LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM":"1",
      "LUMEN_ATOM_NATIVE_MXFP4_GRAPH":"1","LUMEN_ATOM_MXFP4_2D":"1","LUMEN_ATOM_RL_PATCH":"1",
      "LUMEN_ATOM_MAIN_LIFECYCLE":"1","ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM":"1",
      "LUMEN_ATOM_MAIN_AITER_COMPAT":"0","LUMENRL_ATOM_OP_ALIGNMENT":"0","LUMEN_DISABLE_HF_ATTN_PATCH":"1",
      "PYTHONPATH":py,"PYTHONDONTWRITEBYTECODE":"1","CUDA_VISIBLE_DEVICES":"0","HIP_VISIBLE_DEVICES":"0",
      "ROCR_VISIBLE_DEVICES":"0","HOME":"/cbp/home","TMPDIR":"/cbp/tmp","RAY_TMPDIR":"/cbp/tmp/ray",
      "HF_HOME":"/cbp/cache/hf","TRANSFORMERS_CACHE":"/cbp/cache/hf/transformers","HF_HUB_OFFLINE":"1",
      "TRANSFORMERS_OFFLINE":"1","XDG_CACHE_HOME":"/cbp/cache/xdg","TRITON_CACHE_DIR":"/cbp/cache/triton",
      "AITER_JIT_DIR":"/cbp/cache/aiter-jit","TORCH_EXTENSIONS_DIR":"/cbp/cache/torch-extensions",
      "TORCHINDUCTOR_CACHE_DIR":"/cbp/cache/torchinductor","LUMENRL_RAY_PLASMA_DIRECTORY":"/cbp/plasma",
      "LUMENRL_RAY_OBJECT_STORE_MIB":"2048","LUMENRL_RAY_PRIVATE_TEMP_DIR":"/cbp/tmp/ray",
      "RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE":"1","RAY_USAGE_STATS_ENABLED":"0","RAY_DEDUP_LOGS":"0",
      "WANDB_MODE":"disabled","WANDB_DISABLED":"true","SWANLAB_MODE":"disabled","OMP_NUM_THREADS":"1",
      "AITER_LOG_LEVEL":"WARNING","FLYDSL_RUNTIME_CACHE_DIR":"/cbp/cache/flydsl"
    }
    arm=os.environ["NATIVE_MXFP4_FIXED_WORKLOAD_ARM"]
    env["NATIVE_PRECISION_PAIR_ROOT"]="/diagnostic/native-precision-pair-v1"
    env["NATIVE_MXFP4_FIXED_WORKLOAD_ARM"]=arm
    precision=os.environ["NATIVE_PRECISION_PAIR_PRECISION"]
    mx="1" if precision=="mxfp4" else "0"
    env.update({"NATIVE_PRECISION_PAIR_PRECISION":precision,
      "LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM":"0",
      "LUMEN_ATOM_NATIVE_MXFP4_GRAPH":mx,"LUMEN_ATOM_MXFP4_2D":mx,
      "ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM":mx,"LUMEN_FAST_QUANT_DISPATCH":mx,
      "RL2_BF16_GLUON_PREDICATE":"0" if mx=="1" else "1",
      "LUMEN_ATOM_CLEAN_MAIN_RECIPE":"0","ATOM_FORCE_ATTN_TRITON":"0",
      "ATOM_ALIGNED_KV_PACK":"0","LUMEN_ATOM_ALIGNED_GRAPH":"0"})
    env.update({"M64_FUSION_RUN_MODE":os.environ["M64_FUSION_RUN_MODE"],
      "M64_FUSION_OBSERVER":os.environ["M64_FUSION_OBSERVER"],
      "M64_FUSION_OBSERVER_ROOT":"/diagnostic/fusion-observer",
      "M64_FUSION_EVENT_DIR":"/cbp/fusion-events",
      "M64_FUSION_RESULT":"/cbp/fusion-correctness.json",
      "M64_FUSION_SOURCE_PINS":"/diagnostic/fusion/source-pins.json",
      "LUMEN_M64_FUSION_RECEIPT_DIR":"/cbp/fusion-startup-receipts",
      "ATOM_USE_MODEL_SENSITIVE_RMSNORM":"1",
      "LUMEN_ATOM_MXFP4_2D_FUSED_RMS_M64":os.environ["M64_FUSION_ENABLED"],
      "LUMEN_ATOM_MXFP4_2D_PREQUANTIZED":os.environ["M64_FUSION_ENABLED"]})
    row=dict(image_id="sha256:7e88217bda74072f418157e6f637726030df36537a81209c26b6691971a0b888",
      name=name,run_tag=tag,purpose="native-caller-model-gate",expected_mounts=mounts,expected_env=env,
      expected_devices=["/dev/kfd","/dev/dri/renderD128"],
      expected_command=["/diagnostic/fusion-startup/fusion_entrypoint.py","--arm",arm,"--model","/model","--output","/cbp/model-gate-result.json"],
      model_source={"source_host_path":str(Path(model).resolve()),"container_path":"/model",
        "config_path":str(Path(model,"config.json").resolve())})
else:
    raise SystemExit("unknown container contract kind")
Path(output).write_text(json.dumps(row,indent=2,sort_keys=True)+"\n",encoding="utf-8")
PY
}

validate_inspect() {
  local cidfile=$1 expectation=$2 out=$3 final=${4:-0} receipt=${5:-}
  [[ -s $cidfile ]] || return 1
  local cid
  cid=$(cat -- "$cidfile")
  [[ $cid =~ ^[a-f0-9]{64}$ ]] || return 1
  timeout --signal=TERM --kill-after=5s 20s docker inspect "$cid" > "$out.inspect.json" || return 1
  local -a args=(--inspect "$out.inspect.json" --expectation "$expectation" --result-out "$out")
  [[ $final == 1 ]] && args+=(--final)
  [[ -z $receipt ]] || args+=(--model-source-receipt-out "$receipt")
  python3 "$PACKAGE_ROOT/validate_container_inspect.py" "${args[@]}" > /dev/null
}

safe_cleanup_one() {
  local cidfile=$1 expectation=$2 inspect_file=$3 result_file=$4 cid
  [[ -s $cidfile ]] || return 0
  cid=$(cat -- "$cidfile")
  [[ $cid =~ ^[a-f0-9]{64}$ ]] || return 1
  if ! timeout --signal=TERM --kill-after=5s 20s docker inspect "$cid" > "$inspect_file" 2> "$inspect_file.stderr"; then
    grep -Eqi 'no such (object|container)' "$inspect_file.stderr" && return 0
    return 1
  fi
  python3 "$PACKAGE_ROOT/validate_container_inspect.py" \
    --inspect "$inspect_file" --expectation "$expectation" --result-out "$result_file" > /dev/null || return 1
  timeout --signal=TERM --kill-after=5s 30s docker rm -f "$cid" > /dev/null 2>&1
}

cleanup_owned() {
  local i rc=0
  for ((i=${#CIDFILES[@]}-1; i>=0; i--)); do
    safe_cleanup_one "${CIDFILES[$i]}" "${EXPECTATIONS[$i]}" \
      "$GATE/cleanup-$i.inspect.json" "$GATE/cleanup-$i.json" || rc=1
  done
  return "$rc"
}

stop_clock_sampler() {
  [[ -n $CLOCK_PID && $CLOCK_STOPPED == 0 ]] || return 0
  local clock_rc=0
  if kill -0 "$CLOCK_PID" 2>/dev/null; then kill -TERM "$CLOCK_PID" || clock_rc=$?; fi
  wait "$CLOCK_PID" || clock_rc=$?
  CLOCK_STOPPED=1
  python3 - "$RUN_ROOT/clock-sampler-exit.json" "$clock_rc" <<'PY'
import json,sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({'exit_code':int(sys.argv[2]),'scope':'host aggregate clocks only'})+'\n')
PY
  return "$clock_rc"
}

finish() {
  local rc=$?
  trap - EXIT INT TERM HUP
  set +e
  stop_clock_sampler
  local clock_rc=$?
  if [[ $rc == 0 && $clock_rc != 0 ]]; then rc=93; fi
  cleanup_owned
  local cleanup_rc=$?
  if [[ $GPU_TOUCHED == 1 && $POST_IDLE_DONE == 0 ]]; then
    sleep 12
    idle_samples after-exit
    POST_IDLE_RC=$?
    POST_IDLE_DONE=1
  fi
  if [[ $rc == 0 && $cleanup_rc != 0 ]]; then rc=91; fi
  if [[ $rc == 0 && $GPU_TOUCHED == 1 && $POST_IDLE_RC != 0 ]]; then rc=92; fi
  python3 - "$GATE/exit-receipt.json" "$rc" "$PHASE" "$cleanup_rc" "$GPU_TOUCHED" "$POST_IDLE_RC" <<'PY'
import datetime,json,sys
from pathlib import Path
path,rc,phase,cleanup,gpu,post=sys.argv[1:]
receipt={"schema":"native-caller-model-gate-outer-exit-v1","exit_code":int(rc),"phase":phase,
 "owned_container_cleanup_exit_code":int(cleanup),"gpu_touched":bool(int(gpu)),
 "post_idle_exit_code":int(post) if int(gpu) else None,
 "post_idle_status":("passed" if int(post)==0 else "failed_or_not_run") if int(gpu) else "not_applicable_gpu_not_touched",
 "performance_qualified":False,"training_started":False,"paper_ready":False,
 "timestamp_utc":datetime.datetime.now(datetime.timezone.utc).isoformat()}
Path(path).write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n",encoding="utf-8")
print(json.dumps(receipt,sort_keys=True))
PY
  exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

PHASE=host_gpu_map
python3 "$PACKAGE_ROOT/verify_host_gpu_map.py" "$GPU_MAP" > "$GATE/host-gpu-map-check.json"

# Verify the exact model bind through a real Docker create/inspect before
# attesting it. The result receipt is later mounted read-only into the GPU run.
PHASE=model_mount_preflight
MOUNT_NAME=xdai-ncmg-mount-$STAMP-$$
MOUNT_CID=$GATE/model-mount.cid
MOUNT_EXPECT=$GATE/model-mount-expectation.json
MOUNT_INSPECT=$GATE/model-mount-inspect.json
MOUNT_RESULT=$GATE/model-mount-check.json
write_expectation model-source-verifier "$MOUNT_EXPECT" "$MOUNT_NAME" "$MOUNT_CID"
CIDFILES+=("$MOUNT_CID"); EXPECTATIONS+=("$MOUNT_EXPECT")
timeout --signal=TERM --kill-after=5s 30s docker create --pull=never --name "$MOUNT_NAME" --cidfile "$MOUNT_CID" \
  --label owner=xdai --label purpose=native-caller-model-source-verifier --label "run_tag=$TAG" \
  --network none --ipc private --read-only --mount "type=bind,src=$MODEL,dst=/model,readonly" \
  --entrypoint python "$IMAGE" -c pass > "$GATE/model-mount-create.log" 2>&1 || exit 20
validate_inspect "$MOUNT_CID" "$MOUNT_EXPECT" "$MOUNT_RESULT" 0 "$RUN_ROOT/model-source-mount.json" || exit 24
safe_cleanup_one "$MOUNT_CID" "$MOUNT_EXPECT" "$GATE/model-mount-cleanup.inspect.json" "$GATE/model-mount-cleanup.json" || exit 91

PHASE=fusion_import_gate
IMPORT_NAME=xdai-m64-import-$STAMP-$$
IMPORT_CID=$GATE/fusion-import.cid
IMPORT_EXPECT=$GATE/fusion-import-expectation.json
IMPORT_RESULT=$GATE/fusion-import-container-check.json
write_expectation model-gate "$IMPORT_EXPECT" "$IMPORT_NAME" "$IMPORT_CID"
CIDFILES+=("$IMPORT_CID"); EXPECTATIONS+=("$IMPORT_EXPECT")
python3 -B - "$IMPORT_EXPECT" "$IMPORT_CID" <<'PY'
import importlib.util,json,subprocess,sys
from pathlib import Path
path=Path(sys.argv[1]); row=json.loads(path.read_text())
preload_path=Path(row['expected_mounts'][0]['source'])/'fusion-startup'/'cpu_import_preload.py'
spec=importlib.util.spec_from_file_location('m64_cpu_import_preload_receipt_paths',preload_path)
if spec is None or spec.loader is None: raise RuntimeError('cannot load pinned CPU import-preload paths')
preload=importlib.util.module_from_spec(spec); spec.loader.exec_module(preload)
row['purpose']='m64-fusion-model-import'
row['expected_devices']=[]
row['expected_env']['NATIVE_MXFP4_MODEL_GATE_EVENTS'] = preload.CPU_IMPORT_MODEL_GATE_EVENTS_PATH
for key in ('CUDA_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES'):
 row['expected_env'][key]='-1'
row['expected_command']=['-S','/diagnostic/fusion-startup/cpu_import_preload.py',
 '--arch','gfx950','--native-sitecustomize','/native-source/rl_compat/sitecustomize.py',
 '--import-gate','/diagnostic/fusion-import-gate/import_gate.py']
path.write_text(json.dumps(row,sort_keys=True)+'\n')
command=['docker','create','--pull=never','--name',row['name'],'--cidfile',sys.argv[2],
 '--label','owner=xdai','--label','purpose='+row['purpose'],'--label','run_tag='+row['run_tag'],
 '--network','none','--ipc','private','--read-only','--security-opt','label=disable',
 '--workdir','/cbp']
import os
command+=['--user',f'{os.getuid()}:{os.getgid()}']
for mount in row['expected_mounts']:
 command+=['--mount',f"type=bind,src={mount['source']},dst={mount['destination']}"+(',readonly' if mount['read_only'] else '')]
for key,value in row['expected_env'].items():
 command+=['-e',f'{key}={value}']
command+=['--entrypoint','python',row['image_id']]+row['expected_command']
subprocess.run(command,check=True,timeout=60)
PY
validate_inspect "$IMPORT_CID" "$IMPORT_EXPECT" "$IMPORT_RESULT" || exit 24
timeout --signal=TERM --kill-after=15s 180s docker start -a "$(cat "$IMPORT_CID")" \
  > "$GATE/fusion-import.log" 2>&1 || exit 27
validate_inspect "$IMPORT_CID" "$IMPORT_EXPECT" "$IMPORT_RESULT" 1 || exit 27
safe_cleanup_one "$IMPORT_CID" "$IMPORT_EXPECT" "$GATE/fusion-import-cleanup.inspect.json" "$GATE/fusion-import-cleanup.json" || exit 91

PHASE=idle_before_kfd
idle_samples before-kfd || exit 21

PHASE=fresh_kfd
KFD_NAME=xdai-ncmg-kfd-$STAMP-$$
KFD_CID=$GATE/kfd.cid
KFD_EXPECT=$GATE/kfd-expectation.json
KFD_INSPECT=$GATE/kfd-inspect.json
KFD_RESULT=$GATE/kfd-container-check.json
write_expectation kfd "$KFD_EXPECT" "$KFD_NAME" "$KFD_CID"
CIDFILES+=("$KFD_CID"); EXPECTATIONS+=("$KFD_EXPECT")
GPU_DEVICES=(--device=/dev/kfd)
for dev in 136 152 144 128 168 184 176 160; do GPU_DEVICES+=("--device=/dev/dri/renderD$dev"); done
timeout --signal=TERM --kill-after=5s 30s docker create --pull=never --name "$KFD_NAME" --cidfile "$KFD_CID" \
  --label owner=xdai --label purpose=native-caller-model-gate-kfd --label "run_tag=$TAG" \
  --network none --ipc private --shm-size 2g --read-only \
  "${GPU_DEVICES[@]}" --group-add video --group-add "$GPU_DEV_GID" --user "$(id -u):$(id -g)" \
  --workdir /diagnostic --mount "type=bind,src=$PACKAGE_ROOT,dst=/diagnostic,readonly" \
  --mount "type=bind,src=$GATE/kfd-tmp,dst=/tmp" \
  -e "CBP_HOST=$EXPECTED_HOST" -e "CBP_IMAGE=$IMAGE" -e CBP_HOST_KFD_NODE_VERIFIED=1 \
  -e HOME=/tmp -e TMPDIR=/tmp -e XDG_CACHE_HOME=/tmp/cache -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint python "$IMAGE" -m kfd_preflight --host "$EXPECTED_HOST" --image "$IMAGE" \
  --output /tmp/kfd-preflight.json > "$GATE/kfd-create.log" 2>&1 || exit 20
validate_inspect "$KFD_CID" "$KFD_EXPECT" "$KFD_RESULT" || exit 24
GPU_TOUCHED=1
timeout --signal=TERM --kill-after=15s 180s docker start -a "$(cat "$KFD_CID")" \
  > "$GATE/kfd-run.log" 2>&1 || exit 22
timeout --signal=TERM --kill-after=5s 20s docker inspect "$(cat "$KFD_CID")" > "$KFD_INSPECT" || exit 22
python3 "$PACKAGE_ROOT/validate_container_inspect.py" --inspect "$KFD_INSPECT" \
  --expectation "$KFD_EXPECT" --result-out "$KFD_RESULT" --final > /dev/null || exit 22
[[ -s $GATE/kfd-tmp/kfd-preflight.json ]] || { echo 'NO-GO fresh KFD receipt is absent' >&2; exit 22; }
python3 "$PACKAGE_ROOT/validate_kfd_receipt.py" --receipt "$GATE/kfd-tmp/kfd-preflight.json" \
  --host "$EXPECTED_HOST" --output "$GATE/kfd-freshness.json" > /dev/null
safe_cleanup_one "$KFD_CID" "$KFD_EXPECT" "$GATE/kfd-cleanup.inspect.json" "$GATE/kfd-cleanup.json" || exit 91

PHASE=idle_before_model_gate
idle_samples before-model-gate || exit 21
python3 "$PACKAGE_ROOT/validate_kfd_receipt.py" --receipt "$GATE/kfd-tmp/kfd-preflight.json" \
  --host "$EXPECTED_HOST" --output "$GATE/kfd-freshness-at-launch.json" > /dev/null

PHASE=real_model_gate
GATE_NAME=xdai-ncmg-run-$STAMP-$$
GATE_CID=$GATE/model-gate.cid
GATE_EXPECT=$GATE/model-gate-expectation.json
GATE_INSPECT=$GATE/model-gate-inspect.json
GATE_RESULT=$GATE/model-gate-container-check.json
write_expectation model-gate "$GATE_EXPECT" "$GATE_NAME" "$GATE_CID"
CIDFILES+=("$GATE_CID"); EXPECTATIONS+=("$GATE_EXPECT")
timeout --signal=TERM --kill-after=10s 60s docker create --pull=never --name "$GATE_NAME" --cidfile "$GATE_CID" \
  --label owner=xdai --label purpose=native-caller-model-gate --label "run_tag=$TAG" \
  --network none --ipc private --shm-size 8g --read-only --security-opt label=disable \
  --workdir /cbp --device=/dev/kfd --device=/dev/dri/renderD128 --group-add video --group-add "$GPU_DEV_GID" \
  --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$PACKAGE_ROOT,dst=/diagnostic,readonly" \
  --mount "type=bind,src=$NATIVE_SOURCE_ROOT,dst=/native-source,readonly" \
  --mount "type=bind,src=$ATOM,dst=/runtime/atom,readonly" \
  --mount "type=bind,src=$LUMENRL,dst=/runtime/lumenrl,readonly" \
  --mount "type=bind,src=$NATIVE_SOURCE_ROOT/merged-atom-patch,dst=/runtime/lumenrl/lumenrl/engine/inference/atom_patch,readonly" \
  --mount "type=bind,src=$PACKAGE_ROOT/fusion/quant_main.py,dst=/runtime/lumenrl/lumenrl/engine/inference/atom_patch/quant_main.py,readonly" \
  --mount "type=bind,src=/dev/shm/xdai-rack65-20261124/formal-rmsnorm-source-20261128/aiter/ops/rmsnorm.py,dst=/app/aiter-test/aiter/ops/rmsnorm.py,readonly" \
  --mount "type=bind,src=/dev/shm/xdai-rack65-20261124/public-opus-qualification-v1-inputs-c92fdaf9/candidate-v2/candidate/aiter/ops/triton/quant/fused_mxfp4_quant.py,dst=/app/aiter-test/aiter/ops/triton/quant/fused_mxfp4_quant.py,readonly" \
  --mount "type=bind,src=/dev/shm/xdai-rack65-20261124/public-opus-qualification-v1-inputs-c92fdaf9/candidate-v2/candidate/aiter/ops/triton/_triton_kernels/quant/fused_mxfp4_quant.py,dst=/app/aiter-test/aiter/ops/triton/_triton_kernels/quant/fused_mxfp4_quant.py,readonly" \
  --mount "type=bind,src=$NATIVE_SOURCE_ROOT/overlay/lumenrl/engine/inference/atom_ray_server.py,dst=/runtime/lumenrl/lumenrl/engine/inference/atom_ray_server.py,readonly" \
  --mount "type=bind,src=$MODEL,dst=/model,readonly" \
  --mount "type=bind,src=$RUN_ROOT/model-source-mount.json,dst=/evidence/model-source-mount.json,readonly" \
  --mount "type=bind,src=$GPU_MAP,dst=/gpu-map.json,readonly" \
  --mount "type=bind,src=$RUN_ROOT,dst=/cbp" \
  -e "PYTHONPATH=/diagnostic/fusion-startup:/diagnostic/native-precision-pair-v1:/diagnostic/model_gate:/diagnostic/candidate:/native-source/rl_compat:/runtime/lumenrl/rl_patch_boot:/runtime/lumenrl:/runtime/atom:/app/aiter-test" \
  -e PYTHONDONTWRITEBYTECODE=1 -e NATIVE_MXFP4_MODEL_GATE_ROOT=/diagnostic/model_gate \
  -e "M64_FUSION_RUN_MODE=$RUN_MODE" -e "M64_FUSION_OBSERVER=$OBSERVER" \
  -e M64_FUSION_OBSERVER_ROOT=/diagnostic/fusion-observer -e M64_FUSION_RESULT=/cbp/fusion-correctness.json \
  -e M64_FUSION_EVENT_DIR=/cbp/fusion-events \
  -e M64_FUSION_SOURCE_PINS=/diagnostic/fusion/source-pins.json \
  -e LUMEN_M64_FUSION_RECEIPT_DIR=/cbp/fusion-startup-receipts \
  -e ATOM_USE_MODEL_SENSITIVE_RMSNORM=1 \
  -e "LUMEN_ATOM_MXFP4_2D_FUSED_RMS_M64=$FUSION" -e "LUMEN_ATOM_MXFP4_2D_PREQUANTIZED=$FUSION" \
  -e NATIVE_MXFP4_CALLER_ROOT=/diagnostic/candidate -e NATIVE_MXFP4_MODEL_GATE_IMAGE_ID="$IMAGE" \
  -e NATIVE_MXFP4_MODEL_SOURCE_RECEIPT=/evidence/model-source-mount.json \
  -e NATIVE_MXFP4_MODEL_GATE_EVENTS=/cbp/model-gate-events.jsonl -e NATIVE_MXFP4_MODEL_GATE_PHASE_FILE=/cbp/model-gate-phase.txt \
  -e NATIVE_MXFP4_MODEL_GATE_OUTPUT=/cbp/model-gate-result.json \
  -e LUMEN_ATOM_NATIVE_CALLER_BASE_SITECUSTOMIZE=/native-source/rl_compat/sitecustomize.py \
  -e LUMEN_ATOM_RL_PATCH_BOOT_SITE=/runtime/lumenrl/rl_patch_boot/sitecustomize.py \
  -e LUMEN_ATOM_MAIN_ROOT=/runtime/atom -e LUMENRL_ROOT=/runtime/lumenrl -e RL2_EXPECTED_AITER_ROOT=/app/aiter-test \
  -e NATIVE_MXFP4_NATIVE_SOURCE_ROOT=/native-source \
  -e NATIVE_MXFP4_FINAL_BASE_CONFIG=/native-source/final-base-longrun.yaml \
  -e NATIVE_MXFP4_FINAL_CONFIG_GENERATOR=/native-source/rl2_make_final_config.py \
  -e LUMENRL_SMCI_GPU_IDENTITY_MANIFEST=/gpu-map.json -e LUMENRL_EXPECTED_GPU_UUID="$GPU_UUID" -e LUMENRL_EXPECTED_GPU_PCI="$GPU_PCI" \
  -e LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM=0 -e NATIVE_MXFP4_FIXED_WORKLOAD_ARM="$ARM" \
  -e NATIVE_PRECISION_PAIR_ROOT=/diagnostic/native-precision-pair-v1 -e NATIVE_PRECISION_PAIR_PRECISION="$PRECISION" \
  -e LUMEN_ATOM_NATIVE_MXFP4_GRAPH="$MX" -e LUMEN_ATOM_MXFP4_2D="$MX" \
  -e LUMEN_FAST_QUANT_DISPATCH="$MX" -e RL2_BF16_GLUON_PREDICATE="$BF_PREDICATE" \
  -e LUMEN_ATOM_CLEAN_MAIN_RECIPE=0 -e ATOM_FORCE_ATTN_TRITON=0 \
  -e ATOM_ALIGNED_KV_PACK=0 -e LUMEN_ATOM_ALIGNED_GRAPH=0 \
  -e LUMEN_ATOM_RL_PATCH=1 -e LUMEN_ATOM_MAIN_LIFECYCLE=1 -e ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM="$MX" \
  -e LUMEN_ATOM_MAIN_AITER_COMPAT=0 -e LUMENRL_ATOM_OP_ALIGNMENT=0 -e LUMEN_DISABLE_HF_ATTN_PATCH=1 \
  -e CUDA_VISIBLE_DEVICES=0 -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 \
  -e HOME=/cbp/home -e TMPDIR=/cbp/tmp -e RAY_TMPDIR=/cbp/tmp/ray \
  -e HF_HOME=/cbp/cache/hf -e TRANSFORMERS_CACHE=/cbp/cache/hf/transformers -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e XDG_CACHE_HOME=/cbp/cache/xdg -e TRITON_CACHE_DIR=/cbp/cache/triton -e AITER_JIT_DIR=/cbp/cache/aiter-jit \
  -e TORCH_EXTENSIONS_DIR=/cbp/cache/torch-extensions -e TORCHINDUCTOR_CACHE_DIR=/cbp/cache/torchinductor \
  -e LUMENRL_RAY_PLASMA_DIRECTORY=/cbp/plasma -e LUMENRL_RAY_OBJECT_STORE_MIB=2048 -e LUMENRL_RAY_PRIVATE_TEMP_DIR=/cbp/tmp/ray \
  -e RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE=1 -e RAY_USAGE_STATS_ENABLED=0 -e RAY_DEDUP_LOGS=0 \
  -e WANDB_MODE=disabled -e WANDB_DISABLED=true -e SWANLAB_MODE=disabled -e OMP_NUM_THREADS=1 -e AITER_LOG_LEVEL=WARNING -e FLYDSL_RUNTIME_CACHE_DIR=/cbp/cache/flydsl \
  --entrypoint python "$IMAGE" /diagnostic/fusion-startup/fusion_entrypoint.py --arm "$ARM" --model /model --output /cbp/model-gate-result.json > "$GATE/model-gate-create.log" 2>&1 || exit 20
validate_inspect "$GATE_CID" "$GATE_EXPECT" "$GATE_RESULT" 0 "$RUN_ROOT/model-source-mount.json" || exit 24
python3 "$PACKAGE_ROOT/validate_kfd_receipt.py" --receipt "$GATE/kfd-tmp/kfd-preflight.json" \
  --host "$EXPECTED_HOST" --output "$GATE/kfd-freshness-immediate.json" > /dev/null
python3 "$PACKAGE_ROOT/sample_gpu_clocks_v1.py" --out "$RUN_ROOT/clocks-20hz.jsonl" --duration 1800 --interval 0.05 > "$RUN_ROOT/clock-sampler.log" 2>&1 &
CLOCK_PID=$!
sleep 1
kill -0 "$CLOCK_PID" || { echo 'NO-GO clock sampler did not start' >&2; exit 93; }
GPU_TOUCHED=1
timeout --signal=TERM --kill-after=30s 1800s docker start -a "$(cat "$GATE_CID")" \
  > "$GATE/model-gate.log" 2>&1 || exit 25
timeout --signal=TERM --kill-after=5s 20s docker inspect "$(cat "$GATE_CID")" > "$GATE_INSPECT" || exit 25
python3 "$PACKAGE_ROOT/validate_container_inspect.py" --inspect "$GATE_INSPECT" \
  --expectation "$GATE_EXPECT" --result-out "$GATE_RESULT" --final \
  --model-source-receipt-out "$RUN_ROOT/model-source-mount.json" > /dev/null || exit 25
[[ -s $RUN_ROOT/model-gate-result.json ]] || { echo 'NO-GO model-gate result is absent' >&2; exit 26; }
python3 - "$RUN_ROOT/model-gate-result.json" <<'PY' || exit 26
import json,sys
from pathlib import Path
result=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
assert result.get('status')=='complete',result.get('status')
assert result.get('cleanup',{}).get('server_shutdown') is True
assert result.get('schema')=='m64-fusion-fixed2048-cell-v1'
print(json.dumps({'status':'pass','performance_qualified':False,'training_started':False},sort_keys=True))
PY
python3 - "$RUN_ROOT" "$RUN_MODE" <<'PY' || exit 26
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); mode=sys.argv[2]
events=[json.loads(line) for line in (root/'model-gate-events.jsonl').read_text().splitlines() if line.strip()]
pids={int(row['pid']) for row in events if row.get('event')=='precision_pair_worker_startup'}
assert pids, 'no actual model-worker startup events'
for pid in sorted(pids):
 receipt=json.loads((root/'fusion-startup-receipts'/f'm64-fusion-startup-{pid}.json').read_text())
 assert receipt.get('schema')=='lumen-m64-fusion-startup-v1'
 assert receipt.get('pid')==pid and receipt.get('ok') is True
 assert receipt.get('run_mode')==mode and receipt.get('quant_installed') is True
 assert receipt.get('qwen3_hook_installed') is (mode!='baseline')
 assert receipt.get('candidate_sha256')=='81ac7e92ec19a7a37340a1852e1107ce86403687ea6143df92dfc7452bff4fb3'
result={'status':'pass','run_mode':mode,'worker_pids':sorted(pids),'all_worker_startups_attested':True}
(root/'fusion-worker-startup-validation.json').write_text(json.dumps(result,sort_keys=True)+'\n')
print(json.dumps(result,sort_keys=True))
PY
if [[ $RUN_MODE == verify ]]; then
  python3 "$PACKAGE_ROOT/fusion-observer/validate_model_receipt.py" --input "$RUN_ROOT/fusion-correctness.json" \
    > "$GATE/fusion-output-validation.json" || exit 26
fi
safe_cleanup_one "$GATE_CID" "$GATE_EXPECT" "$GATE/runner-cleanup.inspect.json" "$GATE/runner-cleanup.json" || exit 91
stop_clock_sampler || exit 93
sleep 12
idle_samples after-model-gate || { POST_IDLE_RC=$?; POST_IDLE_DONE=1; exit 21; }
POST_IDLE_RC=0; POST_IDLE_DONE=1
PHASE=complete_real_model_gate
echo "NATIVE_PRECISION_PAIR_CELL_COMPLETE run_root=$RUN_ROOT performance_qualified=false training_started=false"
