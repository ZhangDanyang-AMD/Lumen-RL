# M64 fusion import gate

This package is a local CPU reproducer and an image-side import/startup gate for
the frozen M64 fusion candidate. It does not edit the candidate and does not
launch a GPU kernel.

## Required order in the image

1. Set `M64_FUSION_RUN_MODE` to `baseline`, `fusion`, or `verify`
   (`verify` uses the fusion path), plus the approved precision-pair environment. Fusion
   additionally needs
   `LUMEN_ATOM_MXFP4_2D_PREQUANTIZED=1`,
   `LUMEN_ATOM_MXFP4_2D_FUSED_RMS_M64=1`, and
   `ATOM_USE_MODEL_SENSITIVE_RMSNORM=1`.
2. Run the approved native precision-pair startup, which chains Lumen-RL's
   pinned `rl_patch_boot/sitecustomize.py` and registers `_AtomPatchFinder`.
3. Call `fusion_startup_bootstrap.install_after_precision_pair_startup()`.
   It imports `atom.model_ops.linear` first. The existing Lumen finder then
   imports and installs the candidate. Do not call `quant_main.install()`
   directly and do not import `atom.models.qwen3` first.
4. Immediately before the parent loads
   `precision_pair_driver.py`, call
   `import_gate.require_current_process()`.
5. At the start of every worker model-inventory routine, call the same function.
   Each interpreter receives a PID-specific receipt from its own bootstrap;
   this check turns swallowed `sitecustomize` failures into a hard startup
   failure.

The bootstrap writes `m64-fusion-startup-<pid>.json` under
`LUMEN_M64_FUSION_RECEIPT_DIR` on success or failure. It checks the exact
candidate SHA, three pinned ATOM source SHA values, installed hooks, and only
reads PyTorch's `cuda.is_initialized()` flag. It never calls CUDA availability,
device enumeration, or a kernel.

The receipt proves import/install wiring only. An actual image run is still
required to establish that its transitive imports do not initialize a device,
that the public fused AITER operation is available, and that worker startup
works in that image. It does not prove graph capture, numerical correctness, or
performance.

## Local CPU reproduction

Run `python test_import_order.py` with the workspace Python. It drives the real
Lumen `_AtomPatchFinder` and exact frozen `quant_main.py` against minimal fake
ATOM/Torch modules. `qwen3-first` should reproduce the partial-module cycle;
`linear-first` should finish and mark the Qwen3 hook. This intentionally does
not claim that the production image has passed.
