# M64 Qwen3 RMSNorm + MXFP4 model diagnostic

This local package derives only from the approved native precision-pair runner.
It does not incorporate the unapproved gate-up GEMM ABBA v2 or A/B/C triad bundle.

`run_rack65_model_gate.sh TAG MODE` supports:

- `baseline`: native MXFP4, fusion off, correctness observer off.
- `fusion`: same native MXFP4 recipe, M64 post-attention norm/gate-up fusion on,
  correctness observer off.
- `verify`: fusion on with captured same-input split references and comparisons
  after actual request graph replay. All elapsed times in this mode are
  contaminated by diagnostic work and are ineligible as performance evidence.

Every mode explicitly selects `ATOM_USE_MODEL_SENSITIVE_RMSNORM=1`, matching
the original FINAL launcher. Historical precision-pair timing did not explicitly
set that variable and is not a matched baseline for this experiment.

The original precision observer is unchanged. The driver changes only its diagnostic
context-description string. The diagnostic contract selects only context2048
and uses a distinct cell schema; serving and request logic stay identical. It exercises
144 MXFP4 projections and BF16 lm_head, TP1, B64, context 2048 only, output256,
one warmup and three requests each. Fixed output length is diagnostic only;
it is not unchanged-FINAL natural-EOS throughput acceptance.

The candidate and three public AITER source overlays are bound read-only.
Production code, model and dataset are not modified. New kernels remain in AITER.
The exact source-only image import gate must pass before running a GPU cell.
Actual worker graph evidence and model-edge equality are required before timing.

Fresh shared lock, all-eight-GPU idle checks, unskipped KFD receipt, owned-container
inspection/cleanup and post-idle checks remain required for GPU execution.
Only aggregate JSON/resource receipts may be collected. Raw tensors stay on host.

Prepared for isolated image/model qualification. No model or rollout result
is claimed by this package; deployment and execution require separate receipts.

V2 scope correction: historical 8192-token B64 requests exceeded the observed KV
capacity (64*(8192+256)=540672 tokens versus about 516400 for MXFP4). V1 remains
preserved and is retired for model execution. No FINAL configuration, model
length limit, memory allocation, batch size, precision or EOS setting is changed
by this correction; this is an explicitly smaller diagnostic input suite.
Natural-EOS FINAL acceptance remains a separate, uncompleted experiment.

Local derivation `m64-fusion-model-runner-v2-hipcc-guard-v1` adds a scoped
startup guard: while the M64 mode is active, direct AITER `hipcc`
`subprocess.check_output` children inherit the worker environment with only
`M64_FUSION_RUN_MODE` removed. The parent model worker retains its mode and
startup receipts; other child processes keep their original environments.
This prevents the compiler architecture probe from recursively entering the
M64 import gate. CPU-only regression checks cover this environment boundary.
The derived guard has not been run in a production image or on a GPU.

The import-only container runs the CPU preload entry point with
`CUDA_VISIBLE_DEVICES=-1`, `HIP_VISIBLE_DEVICES=-1`, and
`ROCR_VISIBLE_DEVICES=-1`. Before importing AITER or setting its cached
architecture, it requires `/dev/kfd` to be absent and
`torch.cuda.is_initialized() == False`. It then executes the real M64 startup
and `import_gate.py --require-no-gpu`. The later GPU model container keeps the
original device visibility and ordinary architecture detection; it does not
run this CPU preload entry point.

The full derived package is intended for a fresh Rack65 stage at
`/dev/shm/xdai-rack65-20261124/m64-fusion-model-reviewed-20261201-hipcc-guard-v1`.
