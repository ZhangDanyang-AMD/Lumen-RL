# Native MXFP4 MLP GEMM config adapter v3 local repair

This is a local v3 repair derived from the frozen v2 adapter. The v2 source and
archive remain unchanged. V3 preserves the measured configs and shape gates,
but keeps the shared ATOM public GEMM binding identical for the native
preflight.

This isolated adapter supplies the Rack65/gfx950 measured Triton config only
through the native `quant_main._gemm_2d` call. It does not change ATOM, Lumen,
AITER, quantization, kernels, or the existing shared startup hook.

## Activation and startup

`startup/sitecustomize.py` chains the original
`$NATIVE_PRECISION_PAIR_ROOT/startup/sitecustomize.py` first. It requires
`LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM=0` and
`NATIVE_MXFP4_MLP_CONFIG_RECEIPT_DIR` in both experiment arms. It wraps
`quant_main.install()` and waits until ATOM's custom `linear` loader has
returned before resolving source pins and wrapping `quant_main._gemm_2d`.

The candidate is enabled only by the exact value
`NATIVE_MXFP4_MLP_CONFIG_ADAPTER=1`. With the variable unset or any other value,
startup writes a `disabled` per-worker receipt and patches no imports or GEMM
callsites. Candidate startup writes an initial `installed` receipt with zero
counts. On a selected gate-up shape, the wrapped `_gemm_2d` call receives a
local linear proxy that overrides only `gemm_afp4wfp4`; all other attributes
delegate to the real ATOM linear module. The real module's public
`linear.gemm_afp4wfp4` object is never replaced. After each successful
candidate Python GEMM dispatch, the adapter atomically replaces that worker's snapshot at
`$NATIVE_MXFP4_MLP_CONFIG_RECEIPT_DIR/worker-<pid>.json`. Graph replays do not
run the Python wrapper and do not increment counts. Startup markers are
appended to `startup-markers.jsonl` in the same receipt directory.

## Dispatch boundary

Injection requires all of the following:

- the native layer name ends in `.mlp.gate_up_proj` and carries `mxfp4_2d=True`;
- N/K are exactly 24576/4096, input is a 2-D BF16 activation, output is BF16;
- M is exactly 1, 8, 32, or 64;
- the caller did not supply a config;
- the actual packed activation resolves to gfx950;
- installed native, ATOM linear, and AITER public GEMM source hashes match the
  checked pins;
- the AITER wrapper's pinned `_GLUON_DEFAULT_ARCHS` source rule resolves
  `backend=None` to Triton on gfx950. An explicit non-Triton backend receives
  no candidate config.

All other calls receive the original linear module and retain the caller's
config and public GEMM dispatch. A selected candidate call still reaches the
same public AITER GEMM through the local proxy. The adapter does not patch a
kernel or bypass AITER's public API. Adapter import and source-pin failures
are fail-closed before wrappers are patched.

The `linear` pin is SHA-256
`99d9c261494c29fb993243588bbd2704447e2d246dba9cedea66e2a4e653f468`, matching
the frozen source manifest. ATOM's `rl_patch_boot` loader invokes
`quant_main.install()` during `atom.model_ops.linear`'s `exec_module`; the
linear module's import spec remains `_initializing` until that outer import
completes. The adapter keeps its import watcher until then. Candidate install
and source-pin failures write a `failed` worker receipt and marker before
re-raising, then remove the import watcher so normal error reporting can
proceed.

## Measurements bound by the configs

The four configs below come from the 7-block paired gfx950 graph timing and
exact BF16 output receipts under
`outputs/mlp-decode-decode-20261130-v2-timing/output/`. The evidence SHA values
are SHA-256 of the corresponding full timing receipt JSON files.

| M | BLOCK_SIZE_M x BLOCK_SIZE_N x BLOCK_SIZE_K | NUM_KSPLIT | Evidence receipt SHA-256 |
|---:|---:|---:|---|
| 1 | 32 x 32 x 1024 | 1 | `6f352b06537f622ab3f670ddb49c65733ae2e8d8c2dcfd13021925b97e16ac01` |
| 8 | 32 x 32 x 1024 | 1 | `861e191c562db3e59327b2c56755643b2eb76e465b2acce542c59fcc887b1952` |
| 32 | 32 x 32 x 512 | 1 | `e76ec03f0df1d4c3feeec7c442138b36b6e1ee0f4575d543a3905b17ff9253a8` |
| 64 | 64 x 64 x 512 | 1 | `aad20561e7dc6ddcdb7768a9a9f20febcc5dfd34b89ff02b30d51541fc5edf43` |

The measured result justifies testing `gate_up_proj` only; down-projection was
not promoted because its candidate lost at larger decode M. These single-GEMM
receipts do not establish an end-to-end model speedup. The paired model ABBA is
the next validation gate.

## Local contract checks

Run the CPU-only adapter contract suite from this directory:

```powershell
python -m unittest -v test_mlp_gemm_config_adapter.py test_startup_sitecustomize.py
```

The 17 local CPU contract tests cover opt-in isolation, public binding identity,
candidate config delivery through the local proxy, exact shape and projection
matching, source-drift failure, backend/architecture fail-closed behavior,
exception context cleanup, startup chaining, and receipt contents. They do not
import ROCm, load a GPU, execute native preflight, or install this adapter into
a running model process. Rack65 native-preflight and model checks remain
pending parent review and execution.
