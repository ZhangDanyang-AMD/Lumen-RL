# Native MXFP4 fixed-workload diagnostic

This package runs one descriptive A1/B1/B2/A2 block for the pinned Qwen3-8B-Base TP1 serving path. It is intended to be mounted read-only in the approved Rack65 v4 container; only the caller opt-in differs between A and B. The outer v4 runner remains responsible for host, GPU map, lock, KFD, image, disk and idle gates.

The primary measured workload is a two-prompt `generate_batch()` request with 16,384 tokens per prompt, one generated token per sequence, and the resulting M=2 decode tail. Each cell runs one warmup and three timed requests. A separate untimed `generate()` request after refit returns exactly two tokens and proves the public B1 `ReqGraph` replay in phase `post_refit_public_b1`. This proof request is recorded separately and is not included in the primary ABBA latency statistic.

CUDA events bracket the existing native `quant_main._gemm_2d` QKV/O call. The receipt excludes whole-model work and public serving overhead; request wall time includes the complete public call. The observer reads the shared phase marker once per 72-call selected QKV/O forward and records only the four named prefill workload phases. Startup work, graph capture and the separate B1 proof cannot shift the measured request indexes. No comparison GEMM is run by this observer.

## Inputs and environment

Use the environment created by `work/native-caller-model-gate-runner-v4/run_rack65_model_gate.sh`; do not bypass its host or GPU gates. The container must expose the approved model and pinned read-only source roots. The benchmark package requires these additional values to identify the frozen components:

- `NATIVE_MXFP4_FIXED_WORKLOAD_ROOT` — this package directory.
- `NATIVE_MXFP4_MODEL_GATE_ROOT` — the v4 `model_gate` directory.
- `NATIVE_MXFP4_CALLER_ROOT` — pinned candidate directory.
- `NATIVE_MXFP4_MODEL_SOURCE_RECEIPT` — outer runner's read-only model mount receipt.
- `NATIVE_MXFP4_MODEL_GATE_IMAGE_ID` — outer-attested image ID.
- `NATIVE_MXFP4_MODEL_GATE_EVENTS` and `NATIVE_MXFP4_MODEL_GATE_PHASE_FILE` — unique writable per-cell paths set by `run_abba.sh`.
- `NATIVE_MXFP4_FIXED_WORKLOAD_ARM` — set to the current arm before Python starts so `sitecustomize` observes the right route.

The v4 root and its pinned environment provide the FINAL recipe paths, source roots, expected GPU map/UUID/PCI and runtime opt-ins. `LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM` must be unset for A cells and `1` for B cells. The fixed script sets only this arm selector and per-cell receipt paths; all other environment values must come from the outer gate.

## Run one block

From the mounted package directory, with the v4 outer gates already passed:

```bash
bash run_abba.sh /model /cbp/native-caller-fixed-workload/block-001
```

The output directory must not already exist. It contains one JSON result, worker event JSONL and phase marker per server cell, plus `summary.json`. The script starts a fresh Python/engine process for each cell in A1, B1, B2, A2 order. A cell stops on any failed receipt. The summary is descriptive for one ABBA block and explicitly does not allow a performance claim.

## Evidence limitations

Raw per-cell effective configuration and FINAL receipts are retained. ABBA consistency checks project stable identity fields: approved image, pinned source hashes, Base model/config, candidate manifest, FINAL recipe hashes, requested serving config, quantization recipe and GPU UUID/PCI/map hash. Runtime-only differences such as KV-cache block counts are kept in the raw cells and listed under `effective_engine_config_dynamic_differences`; they do not silently alter the pinned requested serving config.

The package does not launch training, alter FINAL settings, or write candidate files. Local unittest coverage checks schema, dispatch/event windows and descriptive aggregation; it is not GPU execution evidence.
