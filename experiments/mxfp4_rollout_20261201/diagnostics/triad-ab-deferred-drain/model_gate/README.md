# Native MXFP4 real-model integration gate

This package is the local, fail-closed harness for the diagnostic described in
`../native-caller-real-model-next-gate.md`. It does not alter the frozen native
caller candidate. Passing it proves only real-model loader, refit, request
graph, and admitted prefill dispatch integration; it does not qualify
performance, full-vocabulary precision, changed-weight refit, or RL training.

**Status: local preparation only; do not launch this driver yet.** The package
has CPU contract and syntax evidence, but the outer wrapper has not yet
provided a verified Base-model mount receipt or demonstrated current host,
resource, and KFD gates. The real worker has not run; script presence does not
mean deployment readiness.

## Runtime contract

Run only after the outer runner has completed its host, device-idle, KFD,
checkpoint, and exact-image gates. The parent runner owns those checks and the
container lifecycle. This package does not start Docker, SSH, transfer files,
request KFD bypasses, or inspect shared GPU processes.

The container must use the exact image in `gate_manifest.json`, expose exactly
one TP1 GPU, and mount these inputs read-only:

- this gate package, at `NATIVE_MXFP4_MODEL_GATE_ROOT`;
- the frozen candidate package at `NATIVE_MXFP4_CALLER_ROOT`;
- the pinned ATOM source at `LUMEN_ATOM_MAIN_ROOT`;
- the pinned Lumen overlay/source at `LUMENRL_ROOT`;
- the image's active AITER checkout at `RL2_EXPECTED_AITER_ROOT`;
- the actual Base asset at host source `$S/data/models/Qwen3-8B-Base`, mounted
  read-only at the explicit container path passed as `--model`, whose
  `config.json` must match the manifest hash;
- the existing RL `sitecustomize.py` named by
  `LUMEN_ATOM_NATIVE_CALLER_BASE_SITECUSTOMIZE` and the boot site named by
  `LUMEN_ATOM_RL_PATCH_BOOT_SITE`.

The three repositories, candidate, and model must be the reviewed copies. Do
not silently refresh pins when a source hash differs. All files and hashes are
rechecked in both the driver and actual ModelRunner worker. The worker receipt
also reports the loaded public AITER GEMM wrapper, config, common GEMM, weight
shuffle, and scale-layout module hashes.

The FINAL base YAML and `rl2_make_final_config.py` are read directly from the
already-existing native FINAL source root, mounted read-only at
`/native-source`. Their manifest pins are checked before engine import; the
gate package does not carry copies. The pinned `train-config.yaml` hash
`4229451d4dc67690bbdb78ed1a8d8557106262ed87b1bd96ddad1dd1c9772d38` is the
generated MXFP4 trainer config and is a different artifact role from the
generator input base YAML (`cd9b31f822b06c47535fcf9fb33bb98cbce103316f6278fb144a5681ea28722c`).
The model gate uses the read-only base YAML and generator pins to identify its
serving recipe; it does not substitute the generated trainer config for the
generator input. Inside a disposable run-root temp directory, it invokes the
pinned generator with `--steps 1`, `--graph-max 1`, and the `lm_head` exclusion,
then maps the serving kwargs through the pinned FINAL `rl_trainer.py` mapping.
Its receipt contains the source atom/vLLM serving fields, effective engine
kwargs, the one-step/B1 diagnostic delta, and the generated config hash. The
driver then records the actual ATOM `Config` after engine construction. It does
not import or start the trainer, create a training checkpoint, or contact W&B.

`PYTHONPATH` must begin with this package's `startup/` directory so Python
loads this diagnostic `sitecustomize.py` in the parent and every spawned
EngineCore worker. Include this package root next so `model_gate_driver` and
`gate_contract` can be imported. The gate hook chains the frozen candidate
startup hook and existing RL bootstrap, then installs the diagnostic observer.
Do not move the gate hook behind either existing startup path.

Set all of these variables before starting Python:

| Variable | Required value |
| --- | --- |
| `NATIVE_MXFP4_MODEL_GATE_ROOT` | Absolute path of this package in the container |
| `NATIVE_MXFP4_CALLER_ROOT` | Absolute path of the frozen candidate package |
| `NATIVE_MXFP4_MODEL_GATE_IMAGE_ID` | Exact verified image ID from the outer runtime inspection, including `sha256:` |
| `NATIVE_MXFP4_MODEL_SOURCE_RECEIPT` | Read-only JSON mount attestation created by the outer runner |
| `NATIVE_MXFP4_MODEL_GATE_EVENTS` | Writable shared-volume JSONL path for worker receipts |
| `NATIVE_MXFP4_MODEL_GATE_PHASE_FILE` | Writable shared-volume phase marker path |
| `NATIVE_MXFP4_MODEL_GATE_OUTPUT` | Writable output JSON path |
| `LUMEN_ATOM_NATIVE_CALLER_BASE_SITECUSTOMIZE` | Absolute path to the existing approved RL base `sitecustomize.py` |
| `LUMEN_ATOM_RL_PATCH_BOOT_SITE` | Absolute path to the pinned RL worker bootstrap site file |
| `LUMEN_ATOM_MAIN_ROOT` | Absolute path to the pinned ATOM source root |
| `LUMENRL_ROOT` | Absolute path to the pinned Lumen source/overlay root |
| `RL2_EXPECTED_AITER_ROOT` | Absolute path to the active, image-matched AITER source root |
| `LUMENRL_SMCI_GPU_IDENTITY_MANIFEST` | Read-only target GPU map; physical entry 3 must be renderD128 / UUID `32a6661453f47532` / PCI `0000:75:00.0` |
| `NATIVE_MXFP4_NATIVE_SOURCE_ROOT` | `/native-source`, the verified read-only native FINAL source bind |
| `NATIVE_MXFP4_FINAL_BASE_CONFIG` | `/native-source/final-base-longrun.yaml` |
| `NATIVE_MXFP4_FINAL_CONFIG_GENERATOR` | `/native-source/rl2_make_final_config.py` |
| `LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM` | `1` |
| `LUMEN_ATOM_NATIVE_MXFP4_GRAPH` | `1` |
| `LUMEN_ATOM_MXFP4_2D` | `1` |
| `LUMEN_ATOM_RL_PATCH` | `1` |
| `LUMEN_ATOM_MAIN_LIFECYCLE` | `1` |
| `ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM` | `1` |

The events, marker, and output must be on paths writable by the parent process
and visible to its spawned worker. Keep them outside the read-only gate and
candidate mounts. Do not put prompt text or tensors in those files; the harness
stores only token hashes, aggregate receipts, source identities, and storage
addresses.

The outer wrapper must allocate a unique, empty run directory for the events,
phase, and output paths before starting Python. The parent `sitecustomize.py`
records its installation event during interpreter startup; the driver checks
that any pre-existing event row belongs to that same process and refuses prior
run data. Keep the model-source receipt read-only in the container.

The model source receipt must have schema `native-mxfp4-model-source-mount-v1`
and contain `source_host_path`, `source_asset: "Qwen3-8B-Base"`,
`container_path`, `mount_read_only: true`, `outer_mount_verified: true`,
`image_id`, and `config_sha256`. The outer runner must fill these fields from
the actual read-only bind-mount inspection, not from a guessed container path.
The gate checks the host source suffix `/data/models/Qwen3-8B-Base`, exact
container target, image, and config hash. The previous public cache path
`/hf/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218`
was used by an earlier canary, but its report does not establish it as the
historical FINAL Qwen3-8B-Base asset; it is deliberately not a default here.

Example receipt shape (the host path must be the expanded, inspected path, not
the literal `$S` variable):

```json
{
  "schema": "native-mxfp4-model-source-mount-v1",
  "source_host_path": "/mnt/data/models/Qwen3-8B-Base",
  "source_asset": "Qwen3-8B-Base",
  "container_path": "/model/Qwen3-8B-Base",
  "mount_read_only": true,
  "outer_mount_verified": true,
  "image_id": "sha256:7e88217bda74072f418157e6f637726030df36537a81209c26b6691971a0b888",
  "config_sha256": "3bd01d7ad7a2e203ecbbe84e24087a51c6d2a108ee4bcc42d0016bf49564983a"
}
```

## Invocation

After substituting the actual container paths and verifying the image ID in the
outer runner, use this shape of command:

```bash
export NATIVE_MXFP4_MODEL_GATE_ROOT=/task/native-caller-model-gate-v1
export NATIVE_MXFP4_CALLER_ROOT=/task/native-mxfp4-native-caller-v1
export NATIVE_MXFP4_MODEL_GATE_IMAGE_ID=sha256:7e88217bda74072f418157e6f637726030df36537a81209c26b6691971a0b888
export NATIVE_MXFP4_MODEL_SOURCE_RECEIPT=/evidence/model-source-mount.json
export NATIVE_MXFP4_MODEL_GATE_EVENTS=/evidence/model-gate-worker-events.jsonl
export NATIVE_MXFP4_MODEL_GATE_PHASE_FILE=/evidence/model-gate-phase.txt
export NATIVE_MXFP4_MODEL_GATE_OUTPUT=/evidence/model-gate-result.json
export LUMEN_ATOM_NATIVE_CALLER_BASE_SITECUSTOMIZE=/task/rl-base/sitecustomize.py
export LUMEN_ATOM_RL_PATCH_BOOT_SITE=/task/rl-bootstrap/sitecustomize.py
export LUMEN_ATOM_MAIN_ROOT=/task/atom
export LUMENRL_ROOT=/task/lumenrl-overlay
export RL2_EXPECTED_AITER_ROOT=/app/aiter-test
export LUMENRL_SMCI_GPU_IDENTITY_MANIFEST=/gpu-map.json
export NATIVE_MXFP4_NATIVE_SOURCE_ROOT=/native-source
export NATIVE_MXFP4_FINAL_BASE_CONFIG=/native-source/final-base-longrun.yaml
export NATIVE_MXFP4_FINAL_CONFIG_GENERATOR=/native-source/rl2_make_final_config.py
export LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM=1
export LUMEN_ATOM_NATIVE_MXFP4_GRAPH=1
export LUMEN_ATOM_MXFP4_2D=1
export LUMEN_ATOM_RL_PATCH=1
export LUMEN_ATOM_MAIN_LIFECYCLE=1
export ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM=1
export PYTHONPATH="$NATIVE_MXFP4_MODEL_GATE_ROOT/startup:$NATIVE_MXFP4_MODEL_GATE_ROOT:${PYTHONPATH:-}"
cd "$NATIVE_MXFP4_MODEL_GATE_ROOT"
python -m model_gate_driver --model /model/Qwen3-8B-Base
```

The example uses illustrative parent-managed mount paths and must be adapted
to the staged container. `/model/Qwen3-8B-Base` is valid only if the outer
runner has verified that it binds the required host Base directory. The
Python process must not run until the outer runner records the real image and
model source identities and completes its idle/KFD gates. Missing paths, an
unverified image or Base mount, source drift, or missing opt-ins are fail-closed
no-go conditions.

The external wrapper still has to supply run-scoped evidence for each item
below before it may invoke the command:

- the required current external KFD receipt and exact image ID;
- the shared lock, free disk, isolated run output paths, and verified
  read-only source mounts;
- aggregate utilization and memory for all visible GPUs showing the selected
  device is idle, without reading shared GPU process IDs or command lines;
- the same aggregate idle/memory check after the driver exits, paired with its
  successful `AsyncLLMEngine.shutdown()` receipt;
- the verified bind from host `$S/data/models/Qwen3-8B-Base` to the exact
  `--model` path, recorded by the model-source receipt;
- the verified read-only bind from the approved native FINAL source root to
  `/native-source`, including both recipe files and the existing `rl_compat`
  startup file;
- the startup path order, environment opt-ins, and shared writable evidence
  directory.

This local package does not perform a remote transfer, create a container,
query GPU utilization, obtain KFD evidence, or bypass a missing external
preflight. An earlier one-run skip approval is not reused.

## Required pass evidence

The output is accepted only if all checks pass in one run: exactly one
`RLHFModelRunner` worker with the pinned runtime and model identities; full
144-target and 72 selected QKV/O inventory; same-checkpoint public SHM refit
from generation 0 to 1; stable live and derived buffer addresses; the actual
ATOM `ReqGraph` B1 capture and replay through public generation before and
after refit; identical short output token IDs across the same-weight reload;
and all 36 QKV plus 36 O linears dispatching the expected AITER ASM wrapper
and symbol at actual M=32768 after refit. During only the `m32768_prefill`
phase, the observer calls the exact public plain fallback captured for each
ASM dispatch, synchronizes the GPU, and compares the two real output tensors
with `torch.equal`; it also records finite-output counts, maximum absolute
difference, RMS difference, output element counts, and sorted layer names.
The pass contract requires one comparison for each of the 72 expected layers,
finite outputs, and exact equality. Output tensors are discarded immediately
and are never written to receipts. These extra plain GEMMs are diagnostic work
and do not measure speedup. Requested prompt sizes or a direct caller graph do
not substitute for these receipts.

The package currently has not run on GPU. A local CPU contract check can
validate receipt logic and public API structure, but cannot qualify the real
worker or any kernel execution.
