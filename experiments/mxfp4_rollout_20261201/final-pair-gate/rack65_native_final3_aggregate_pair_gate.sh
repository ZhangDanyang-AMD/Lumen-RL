#!/usr/bin/env bash
# Same FINAL3 recipe, native graph BF16 or native graph MXFP4; no C4 overlays.
# Sources must be frozen and staged into a fresh run root before calling.
set -euo pipefail
S=/dev/shm/xdai-rack65-20261124
IMAGE=sha256:7e88217bda74072f418157e6f637726030df36537a81209c26b6691971a0b888
LOCK=$S/.rl-perf.lock
export DOCKER_HOST=unix:///var/run/docker.sock
unset DOCKER_CONTEXT
[[ $# -eq 3 ]] || { echo 'usage: wrapper ARM TAG RUN_ROOT' >&2; exit 2; }
ARM=$1
TAG=$2
RUN_ROOT_ARG=$3
[[ $TAG =~ ^[A-Za-z0-9_-]+$ && ( $ARM == mxfp4 || $ARM == bf16bf16 ) ]] || exit 2
[[ -z ${RL2_EXTRA_ENV:-} && -z ${RL2_SET:-} && -z ${RACK65_SKIP_EXTERNAL_KFD_PREFLIGHT_BY_USER_DECISION:-} ]] || {
  echo 'NO-GO unexpected overrides or skipped KFD request' >&2; exit 2;
}
# These two arms take configuration only from the frozen launcher and positional arm.
# Do not inherit profiling, actor queue, cache-seeding, runtime-path or tuning overrides.
for inherited_name in "${!RL2_@}"; do unset "$inherited_name"; done
export RL2_RUNTIME_SRC="$S/shm/r2mx-opalign2-20261110/runtime"
RUNTIME_TREE_SHA256=3ad4a11a8f8d440e0ef45ed5e8b39cd6f42b8729fc22c9709a77998a6f86e85c
KFD_HELPER_ROOT=$S/native-caller-fixed-workload-reviewed-20261130-v1
KFD_HELPER=$KFD_HELPER_ROOT/kfd_preflight.py
KFD_HELPER_SHA256=7b8f92416ed35519e59f402e2c2c2e94b12376d9b265ec07b14454d11b1fc82d
GPU_MAP=$S/atom-main-migration-20261118/configs/rack65-physical-gpu-map.json
runtime_actual=$(cd "$RL2_RUNTIME_SRC" && find lumen -type f -name '*.py' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
[[ $runtime_actual == "$RUNTIME_TREE_SHA256" ]] || { echo 'NO-GO runtime source identity changed' >&2; exit 3; }
LAUNCHER_SHA256=$(sha256sum "${BASH_SOURCE[0]}" | cut -d' ' -f1)
EXPECTED_RUN_ROOT=$S/atom-main-migration-20261118/results/rl2-$TAG-rack65
[[ -d $RUN_ROOT_ARG ]] || { echo 'NO-GO run root must be freshly staged' >&2; exit 3; }
RUN_ROOT=$(realpath -e -- "$RUN_ROOT_ARG")
[[ $RUN_ROOT == "$EXPECTED_RUN_ROOT" ]] || { echo 'NO-GO unexpected canonical run root' >&2; exit 3; }
[[ -s $RUN_ROOT/SHA256SUMS && -s $RUN_ROOT/run_native_mxfp4_final3_rack65.sh ]] || {
  echo 'NO-GO native frozen package manifest/runner missing' >&2; exit 3;
}
(cd "$RUN_ROOT" && sha256sum --strict -c SHA256SUMS)
# Atomically prohibit reuse, including failed/partial attempts. Old outputs stay intact.
mkdir "$RUN_ROOT/.native-launch-started" || { echo 'NO-GO prior launch exists' >&2; exit 3; }
printf '%s\n' "$ARM" > "$RUN_ROOT/.native-launch-started/arm"

# Independent FINAL3 gate: preserve the bounded lock, idle, KFD, and timeout envelope.
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
GATE=$RUN_ROOT/gates/$STAMP-$$
mkdir -p "$RUN_ROOT/gates"
mkdir "$GATE"
exec 9>>"$LOCK"
flock -n 9 || {
  echo 'NO-GO: shared rack65 performance lock is held' >&2
  exit 19
}
printf 'pid=%s\ntag=%s\nlock=%s\nlock_fd=9\nimage=%s\nrun_root=%s\n' \
  "$$" "$TAG" "$LOCK" "$IMAGE" "$RUN_ROOT" > "$GATE/lock-receipt.txt"
KFD_NAME=xdai-$TAG-kfd-$STAMP-$$
TRAIN_NAME=xdai-$TAG-final3-$STAMP-$$
KFD_CIDFILE=$GATE/kfd.cid
TRAIN_CIDFILE=$GATE/training.cid
KFD_RC=-1
KFD_CLEANUP_RC=-1
RUNNER_RC=-1
POST_IDLE_RC=-1
CLEANUP_RC=0
GPU_TOUCHED=0
PHASE=source-gates
printf 'launcher_sha256=%s\nruntime_tree_sha256=%s\nkfd_helper_sha256=%s\n' \
  "$LAUNCHER_SHA256" "$RUNTIME_TREE_SHA256" "$KFD_HELPER_SHA256" >> "$GATE/lock-receipt.txt"
printf '%s\n' "$LAUNCHER_SHA256" > "$GATE/launcher.sha256"
printf '%s\n' "$RUNTIME_TREE_SHA256" > "$GATE/runtime-tree.sha256"
[[ -c /dev/kfd && -d /dev/dri ]] || {
  echo 'NO-GO: host KFD or DRM device nodes are unavailable' >&2
  exit 3
}
[[ $(timeout --signal=TERM --kill-after=5s 30s docker image inspect --format '{{.Id}}' "$IMAGE") == "$IMAGE" ]] || {
  echo 'NO-GO: pinned RL2 image is not present as the expected image ID' >&2
  exit 3
}
GPU_DEV_GID=$(stat -c '%g' /dev/kfd)
HOST_FQDN=$(hostname -f 2>/dev/null || hostname)
HOST_SHORT=$(hostname -s 2>/dev/null || hostname)
[[ -s $KFD_HELPER && -s $GPU_MAP ]] || {
  echo 'NO-GO: the public KFD helper or physical GPU map is unavailable' >&2
  exit 3
}
KFD_HELPER_ACTUAL=$(sha256sum -- "$KFD_HELPER" | cut -d' ' -f1)
[[ $KFD_HELPER_ACTUAL == "$KFD_HELPER_SHA256" ]] || {
  echo 'NO-GO: public KFD helper hash differs from the reviewed pin' >&2
  exit 3
}
printf '%s\n' "$KFD_HELPER_ACTUAL" > "$GATE/kfd-helper.sha256"
mapfile -t RENDER_NODES < <(python3 - "$GPU_MAP" <<'PY'
import json,sys
from pathlib import Path
mapping=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
physical=mapping.get("physical",{})
nodes=[]
for i in range(8):
    node=physical.get(str(i),{}).get("render","")
    if not isinstance(node,str) or not node.startswith("renderD"):
        raise SystemExit(f"invalid Rack65 render map entry for physical GPU {i}")
    nodes.append("/dev/dri/"+node)
if len(set(nodes)) != 8:
    raise SystemExit("Rack65 render map does not identify eight distinct render nodes")
for node in nodes:
    print(node)
PY
)
[[ ${#RENDER_NODES[@]} == 8 ]] || {
  echo 'NO-GO: physical GPU map did not provide exactly eight render nodes' >&2
  exit 3
}
for node in "${RENDER_NODES[@]}"; do
  [[ -c $node ]] || { echo "NO-GO: mapped render node is unavailable: $node" >&2; exit 3; }
done

# Keep the performance lock across preflight, workload, and post-run evidence.
idle_samples() {
  local phase=$1 overall=0 sample state_rc clock_rc gate_rc
  local output=$GATE/gpu-idle-$phase.jsonl
  : > "$output"
  for sample in 1 2 3; do
    state_rc=0; clock_rc=0
    timeout --signal=TERM --kill-after=5s 20s rocm-smi --showuse --showmeminfo vram > "$GATE/.gpu-state.tmp" 2>&1 || state_rc=$?
    timeout --signal=TERM --kill-after=5s 20s rocm-smi --showclocks > "$GATE/.gpu-clocks.tmp" 2>&1 || clock_rc=$?
    gate_rc=0
    python3 - "$GATE" "$output" "$sample" "$phase" "$state_rc" "$clock_rc" <<'PY' || gate_rc=$?
import datetime, json, pathlib, re, sys
root = pathlib.Path(sys.argv[1]); output = pathlib.Path(sys.argv[2])
sample, phase = int(sys.argv[3]), sys.argv[4]
command_rcs = {"rocm_smi_state": int(sys.argv[5]), "rocm_smi_clocks": int(sys.argv[6])}
state = (root / '.gpu-state.tmp').read_text(errors='replace')
clocks = (root / '.gpu-clocks.tmp').read_text(errors='replace')
use, mem = {}, {}
use_rows, mem_rows = [], []
for line in state.splitlines():
    m = re.search(r'GPU\[(\d+)\].*GPU use \(%\):\s*(\d+)', line)
    if m:
        use[int(m.group(1))] = int(m.group(2))
        use_rows.append(int(m.group(1)))
    m = re.search(r'GPU\[(\d+)\].*VRAM Total Used Memory \(B\):\s*(\d+)', line)
    if m:
        mem[int(m.group(1))] = int(m.group(2))
        mem_rows.append(int(m.group(1)))
devices = [{"gpu": i, "utilization_pct": use.get(i), "vram_used_bytes": mem.get(i)}
           for i in range(8)]
status = "pass" if (
    all(rc == 0 for rc in command_rcs.values())
    and len(use_rows) == 8 and len(mem_rows) == 8
    and set(use_rows) == set(range(8)) and set(mem_rows) == set(range(8))
    and set(use) == set(range(8)) and set(mem) == set(range(8))
    and all(use[i] == 0 and mem[i] <= 1_000_000_000 for i in range(8))
    and bool(clocks.strip())
) else "fail"
row = {"schema": "rl2-aggregate-gpu-idle/v1", "phase": phase, "sample": sample,
       "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
       "status": status, "devices": devices,
       "idle_gate_mode": "aggregate_only",
       "shared_process_inspection_performed": False,
       "command_exit_codes": command_rcs, "clock_snapshot": clocks[:4000]}
with output.open('a', encoding='utf-8') as stream:
    stream.write(json.dumps(row, sort_keys=True) + '\n'); stream.flush()
print(json.dumps({"phase": phase, "sample": sample, "status": status,
                  "idle_gate_mode": "aggregate_only"}, sort_keys=True))
raise SystemExit(0 if status == "pass" else 1)
PY
    rm -f "$GATE/.gpu-state.tmp" "$GATE/.gpu-clocks.tmp"
    if [[ $gate_rc -ne 0 ]]; then overall=21; fi
    [[ $sample == 3 ]] || sleep 5
  done
  return "$overall"
}

cleanup_owned_containers() {
  local stage cidfile expected_name cid actual rc=0
  for stage in kfd training; do
    if [[ $stage == kfd ]]; then
      cidfile=$KFD_CIDFILE; expected_name=$KFD_NAME
    else
      cidfile=$TRAIN_CIDFILE; expected_name=$TRAIN_NAME
    fi
    [[ -s $cidfile ]] || continue
    cid=$(cat -- "$cidfile")
    [[ $cid =~ ^[a-f0-9]{64}$ ]] || { echo "NO-GO invalid $stage container CID" >&2; rc=1; continue; }
    actual=$(timeout --signal=TERM --kill-after=5s 20s docker inspect --format '{{.Name}} {{.Image}}' "$cid" 2>"$GATE/$stage-cleanup-inspect.stderr") || {
      if ! grep -Eqi 'no such (object|container)' "$GATE/$stage-cleanup-inspect.stderr"; then
        echo "NO-GO could not verify $stage container ownership" >&2; rc=1
      fi
      continue
    }
    [[ $actual == "/$expected_name $IMAGE" ]] || {
      echo "NO-GO refusing to remove $stage container with unexpected name/image: $actual" >&2
      rc=1
      continue
    }
    timeout --signal=TERM --kill-after=5s 30s docker rm -f "$cid" >>"$GATE/owned-container-cleanup.log" 2>&1 || rc=1
  done
  return "$rc"
}

finish() {
  local rc=$?
  trap - EXIT
  trap '' INT TERM HUP
  set +e
  cleanup_owned_containers
  CLEANUP_RC=$?
  if [[ $GPU_TOUCHED == 1 && $POST_IDLE_RC == -1 ]]; then
    sleep 12
    idle_samples after-workload
    POST_IDLE_RC=$?
  fi
  if [[ $rc == 0 && $CLEANUP_RC != 0 ]]; then rc=91; fi
  if [[ $rc == 0 && $POST_IDLE_RC != 0 ]]; then rc=92; fi
  python3 - "$GATE/owned-exit-receipt.json" "$TAG" "$RUN_ROOT" "$rc" "$PHASE" "$KFD_RC" "$KFD_CLEANUP_RC" "$RUNNER_RC" "$POST_IDLE_RC" "$IMAGE" "$CLEANUP_RC" "$KFD_CIDFILE" "$TRAIN_CIDFILE" "$KFD_NAME" "$TRAIN_NAME" "$LAUNCHER_SHA256" "$RUNTIME_TREE_SHA256" "$KFD_HELPER_SHA256" <<'PY'
import datetime, json, os, sys
from pathlib import Path
path, tag, root, rc, phase, kfd_rc, kfd_cleanup_rc, runner_rc, post_rc, image, cleanup_rc, kfd_path, train_path, kfd_name, train_name = sys.argv[1:16]
launcher_sha256, runtime_tree_sha256, kfd_helper_sha256 = sys.argv[16:19]
def cid(path):
    p = Path(path)
    return p.read_text(encoding='utf-8').strip() if p.is_file() else None
receipt = {
    'schema': 'rl2-final-native-owned-exit/v1',
    'status': 'passed' if int(rc) == 0 else 'failed_or_no_go',
    'comparison_class': 'aggregate_idle_pair_candidate',
    'performance_pair_accepted': False,
    'idle_gate_schema': 'rl2-aggregate-gpu-idle/v1',
    'kfd_helper_sha256': kfd_helper_sha256,
    'tag': tag, 'run_root': root, 'phase': phase,
    'wrapper_exit_code': int(rc), 'kfd_exit_code': int(kfd_rc),
    'kfd_cleanup_exit_code': int(kfd_cleanup_rc), 'runner_exit_code': int(runner_rc),
    'post_idle_exit_code': int(post_rc), 'owned_cleanup_exit_code': int(cleanup_rc),
    'container_ids': {'kfd': cid(kfd_path), 'training': cid(train_path)},
    'container_names': {'kfd': kfd_name, 'training': train_name},
    'image_id': image, 'launcher_sha256': launcher_sha256, 'runtime_tree_sha256': runtime_tree_sha256,
    'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z'),
}
temporary = Path(path + '.tmp')
with temporary.open('x', encoding='utf-8') as stream:
    stream.write(json.dumps(receipt, sort_keys=True, indent=2) + '\n')
os.replace(temporary, path)
print(json.dumps(receipt, sort_keys=True))
PY
  receipt_rc=$?
  if [[ $rc == 0 && $receipt_rc != 0 ]]; then rc=94; fi
  exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

idle_samples before-kfd || {
  echo 'NO-GO: one or more of three pre-KFD idle samples failed' >&2
  exit 21
}

PHASE=kfd-smoke
KFD_TMP=$GATE/kfd-tmp
mkdir -m 700 -- "$KFD_TMP"
KFD_DEVICES=(--device=/dev/kfd)
for render_node in "${RENDER_NODES[@]}"; do KFD_DEVICES+=("--device=$render_node"); done
set +e
timeout --signal=TERM --kill-after=5s 30s docker create --pull=never --name "$KFD_NAME" \
  --cidfile "$KFD_CIDFILE" --label owner=xdai --label purpose=final3-kfd \
  --label "run_tag=$TAG" --network none --ipc private --read-only "${KFD_DEVICES[@]}" \
  --group-add video --group-add "$GPU_DEV_GID" --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$KFD_HELPER,dst=/kfd_preflight.py,readonly" \
  --mount "type=bind,src=$KFD_TMP,dst=/tmp" \
  -e "CBP_HOST=$HOST_FQDN" -e "CBP_IMAGE=$IMAGE" -e CBP_HOST_KFD_NODE_VERIFIED=1 \
  -e HOME=/tmp -e TMPDIR=/tmp -e XDG_CACHE_HOME=/tmp/cache -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONFAULTHANDLER=1 -e PYTHONUNBUFFERED=1 \
  --entrypoint python "$IMAGE" -B /kfd_preflight.py --host "$HOST_FQDN" --image "$IMAGE" \
  --output /tmp/kfd-preflight.json > "$GATE/kfd-container-create.stdout" 2> "$GATE/kfd-container-create.stderr"
KFD_CREATE_RC=$?
if [[ $KFD_CREATE_RC == 0 && -s $KFD_CIDFILE ]]; then
  GPU_TOUCHED=1
  timeout --signal=TERM --kill-after=15s 180s docker start -a "$(cat -- "$KFD_CIDFILE")" \
    > "$GATE/kfd-container-smoke.log" 2>&1
  KFD_RC=$?
  if [[ $KFD_RC == 0 && ! -s $KFD_TMP/kfd-preflight.json ]]; then KFD_RC=22; fi
  if [[ $KFD_RC == 0 ]]; then
    cp -- "$KFD_TMP/kfd-preflight.json" "$GATE/kfd-container-smoke.json"
  fi
elif [[ $KFD_CREATE_RC != 0 ]]; then
  KFD_RC=$KFD_CREATE_RC
else
  KFD_RC=24
fi
set -e
set +e
cleanup_owned_containers
KFD_CLEANUP_RC=$?
set -e
CLEANUP_RC=$KFD_CLEANUP_RC
[[ $KFD_CLEANUP_RC == 0 ]] || { echo 'NO-GO: owned KFD container cleanup failed' >&2; exit 23; }
[[ $KFD_RC == 0 ]] || { echo 'NO-GO: pinned-image eight-device KFD smoke failed' >&2; exit 22; }

python3 - "$GATE/kfd-container-smoke.json" "$IMAGE" "$HOST_FQDN" "$HOST_SHORT" <<'PY'
import datetime, json, sys
from pathlib import Path
smoke = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
expected_image, host_fqdn, host_short = sys.argv[2:5]
assert smoke.get('schema') == 'native-caller-model-gate-kfd-v1'
assert smoke.get('status') == 'pass' and smoke.get('skip_used') is False
assert smoke.get('image_id') == expected_image
assert smoke.get('host') in {host_fqdn, host_short}
assert smoke.get('host_kfd_node') is True and smoke.get('container_kfd_access') is True
assert smoke.get('device_count') == 8
assert smoke.get('gpu_smoke_kernel_sums') == [136] * 8
assert str(smoke.get('arch', '')).startswith('gfx950')
stamp = datetime.datetime.fromisoformat(smoke['timestamp_utc'])
assert stamp.tzinfo is not None and stamp.utcoffset() == datetime.timedelta(0)
age = (datetime.datetime.now(datetime.timezone.utc) - stamp).total_seconds()
assert 0 <= age <= 300, age
print(json.dumps({k: smoke[k] for k in ('schema','status','image_id','device_count','timestamp_utc','host','skip_used')}, sort_keys=True))
PY
cp -- "$GATE/kfd-container-smoke.json" "$GATE/kfd-preflight.json"

python3 - "$GATE/kfd-preflight.json" "$IMAGE" "$HOST_FQDN" "$HOST_SHORT" <<'PY'
import datetime, json, sys
from pathlib import Path
receipt = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
assert receipt.get('status') == 'pass' and receipt.get('skip_used') is False
assert receipt.get('image_id') == sys.argv[2]
assert receipt.get('device_count') == 8 and receipt.get('gpu_smoke_kernel_sums') == [136] * 8
assert receipt.get('host') in {sys.argv[3], sys.argv[4]}
stamp = datetime.datetime.fromisoformat(receipt['timestamp_utc'].replace('Z', '+00:00'))
age = (datetime.datetime.now(datetime.timezone.utc) - stamp).total_seconds()
assert 0 <= age <= 300, age
print(json.dumps({'status':'pass', 'age_seconds':round(age, 3), 'host':receipt['host']}, sort_keys=True))
PY
sha256sum "$GATE/kfd-preflight.json" > "$GATE/kfd-preflight.sha256"

PHASE=post-kfd-idle
# Let completed GPU/container activity settle before idle sampling.
sleep 12
idle_samples before-workload || {
  echo 'NO-GO: one or more of three pre-workload idle samples failed' >&2
  exit 21
}

# The inner runner verifies that fd 9 still names the shared lock. The outer
# timeout bounds it and the shared CID lets EXIT/signal cleanup remove its daemon container.
export RL2_KFD_RECEIPT="$GATE/kfd-preflight.json"
export RL2_STEPS=3 RL2_FINAL=1 RL2_ALIGNED_GRAPH=0 RL2_C1=0 RL2_GRAPH_MAX=64
export RL2_PRECISION="$ARM"
if [[ $ARM == mxfp4 ]]; then
  export RL2_FINAL_NATIVE_MXFP4_GRAPH=1 RL2_EXCLUDE_LAYER=lm_head
else
  export RL2_FINAL_NATIVE_MXFP4_GRAPH=0
  unset RL2_EXCLUDE_LAYER
fi
unset RL2_EXTRA_ENV RL2_SET
export RL2_CONTAINER_NAME="$TRAIN_NAME" RL2_CONTAINER_CIDFILE="$TRAIN_CIDFILE"
PHASE=training
set +e
timeout --signal=TERM --kill-after=60s 45000s bash "$RUN_ROOT/run_native_mxfp4_final3_rack65.sh" --locked "$TAG" \
  > "$GATE/rl2step.stdout.log" 2>&1
RUNNER_RC=$?
set -e
if [[ $RUNNER_RC == 0 && ! -s $TRAIN_CIDFILE ]]; then
  echo 'NO-GO: successful FINAL3 runner did not produce its owned training container CID' >&2
  RUNNER_RC=25
fi

PHASE=post-workload-idle
set +e
cleanup_owned_containers
CLEANUP_RC=$?
set -e
sleep 12
POST_IDLE_RC=0
idle_samples after-workload || POST_IDLE_RC=$?
if [[ $KFD_RC != 0 ]]; then
  wrapper_rc=$KFD_RC
elif [[ $RUNNER_RC != 0 ]]; then
  wrapper_rc=$RUNNER_RC
elif [[ $POST_IDLE_RC != 0 ]]; then
  wrapper_rc=$POST_IDLE_RC
elif [[ $CLEANUP_RC != 0 ]]; then
  wrapper_rc=91
else
  wrapper_rc=0
fi
PHASE=complete
echo "FINAL_AB_GATE_END rc=$wrapper_rc tag=$TAG gate=$GATE"
exit "$wrapper_rc"
