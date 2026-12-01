# FINAL3 aggregate-idle paired wrapper v2

This is a new local derivation from `native-final3-aggregate-pair-v1`.
`rack65_native_final3_aggregate_pair_gate.sh` SHA-256 is pinned in
`LOCAL_SHA256SUMS`. Do not edit the wrapper after staging it for either arm;
both arms must run the exact same bytes so their `launcher_sha256` matches.

The change from pair v1 is limited to the outer KFD preflight invocation. It
reuses the already staged public helper at
`/dev/shm/xdai-rack65-20261124/native-caller-fixed-workload-reviewed-20261130-v1/kfd_preflight.py`
and verifies its SHA-256 (`7b8f92416ed35519e59f402e2c2c2e94b12376d9b265ec07b14454d11b1fc82d`)
before execution. The wrapper maps all eight render nodes from the rack65
physical GPU map, provides private IPC, read-only container root, the helper as
a read-only mount, and the run gate's writable `kfd-tmp` mount at `/tmp` with
`HOME=/tmp`, `TMPDIR=/tmp`, `PYTHONFAULTHANDLER=1`, and
`PYTHONUNBUFFERED=1`. The helper's exact SHA is written to the gate and
terminal receipt, and the derived acceptance reducer requires that pin.

The KFD receipt still has to report eight `gfx950` devices, per-device smoke
sums `[136] * 8`, the expected host and image, an unskipped KFD check, and a
fresh UTC timestamp. Container cleanup remains restricted to its exact CID,
expected name, and pinned image. No helper code is copied or uploaded by this
change; it relies on the reviewed helper already staged on rack65.

The earlier BF16 v3 KFD launch ended with outer code 22 and KFD code 139,
cleanup 0 and post-idle 0, before any training container was created. Its
stdout/stderr were empty, so the failure cause is unknown. This revision adopts
the public helper's verified runtime environment and adds fault-handler and
unbuffered diagnostics; it does not claim to have identified the earlier 139
cause. The prior inline smoke used `torch.cuda.is_available()` followed by a
generic `device="cuda"` tensor operation. The pinned helper instead selects
each explicit CUDA index, checks its architecture, and synchronizes that
device. This is the observed implementation difference, not a proven cause.

The inner FINAL training command and arm recipe are unchanged: 3 steps, graph
max 64, C1 off, aligned graph off, BF16 native MXFP4 graph off; MXFP4 native
graph on with `lm_head` excluded. The existing FINAL config, graph/replay,
precision/source identity, KL, raw rollout accounting, throughput, lock,
timeout, and aggregate-idle gates remain active. The terminal record marks the
helper pin but does not claim that a pair is accepted until the reducer has
validated both complete runs.

## Local checks

```powershell
<bundled-python> -m unittest discover -s work/native-final3-aggregate-pair-v2 -v
<Git-bash> -n work/native-final3-aggregate-pair-v2/rack65_native_final3_aggregate_pair_gate.sh
```

Tests use synthetic ROCm SMI data and local receipts only. They do not connect
to SSH or Docker, inspect live GPUs, stage files, or launch workloads.
