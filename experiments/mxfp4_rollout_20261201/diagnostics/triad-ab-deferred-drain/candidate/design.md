# Native MXFP4 caller integration candidate v1

## Scope and evidence

This is an isolated, default-off Python integration candidate. It adds no GPU
kernel and embeds no Lumen, ATOM, or AITER implementation source. It calls the
existing public AITER weight/scale layout helpers and `gemm_a4w4_asm` wrapper.
The canonical MXFP4 weight bytes and scales are produced by the existing
recipe and passed through unchanged; this candidate only creates derived
preshuffled layouts. `lm_head` is never eligible for ASM and keeps its BF16
plain path.

`startup/sitecustomize.py` chains the existing RL compatibility
`sitecustomize.py` through an explicit path and installs a loader hook only
when `LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM=1`. The hook verifies the pinned public
ATOM ModelRunner source and wraps its existing `_build_and_load_model` method.
After that original method returns, and before the runner can execute, it
resolves `config.model/config.json`, checks its SHA-256 against the verified
Qwen3-8B-Base asset, checks the serialized and loaded HF architecture fields,
validates inventories, and installs the worker-local caller. Missing or
unreadable local config files fail closed; a model ID that does not resolve to
the reviewed local asset is not sufficient evidence for enabling this hook.
With the opt-in absent it only chains the existing RL startup file.

The first phase-guard screen showed a large per-call validation cost, but its
P/B paired control had a strong order effect. A follow-up steady run used a
counterbalanced P/B order and remeasured 12 exact shapes with 1008 samples.
All 12 rows passed bitwise pre/post checks and timing-stability gates; order
disagreement was at most 1.775%. Same-run plain/boundary ratios were 1.290–
1.378x for QKV and 1.227–1.259x for O. This supports this exact synthetic
operator candidate only. The independent summary explicitly records
`goal_achieved=false` and `production_promoted=false`; no model, graph,
refit, or rollout gain is established. This package remains default-off and
carries no production or rollout claim.

## Exact fast-path scope

ASM is considered only for the twelve bitwise-qualified QKV/O shapes:

| Projection | N | K | M values |
| --- | ---: | ---: | --- |
| `qkv_proj` | 6144 | 4096 | 32723, 32728, 32735, 32746, 32764, 32768 |
| `o_proj` | 4096 | 4096 | 32723, 32728, 32735, 32746, 32764, 32768 |

All irregular M inputs are zero-padded to 32768 after the existing activation
quantizer, including their existing MXFP4 payload and scale rows, then cropped
after GEMM. This does not requantize or change the quantization recipe. Any
other layer, shape, output dtype, or graph-capture call uses the supplied
existing plain callable. Assembly admission additionally requires the public
AITER configuration query for `(32768,N,K)` to return the screened gfx950
kernel symbol with split-K zero.

## Caller and lifecycle seam

The separate `native_integration.py` adapter wraps the existing native
`quant_main._gemm_2d` call context and AITER's public
`linear.gemm_afp4wfp4` binding. Native activation quantization, output
allocation, cropping, and reshape remain in the pinned native caller. Within
the active call context, the adapter supplies canonical parameter objects to
`NativeMxfp4Caller`; every fallback invokes the exact original public GEMM with
its original arguments. Only the 72 preflight-listed QKV/O linears are
registered, and the dispatch itself admits only the exact twelve measured
shapes. The caller is constructed with the dedicated opt-in set to `1` and
has no import-time or environment side effects.

After the worker refit hooks install, the adapter adds a bounded
`native_mxfp4_caller` snapshot to the existing worker refit receipt. This
reports the generation, selected layer count, ASM/plain counters, and last
dispatch outcome without serializing tensors or model outputs.

The lifecycle hook belongs in the actual ModelRunner worker's
`atom.rollout.weight_updater.WeightUpdaterMixin`, not the parent
`ATOMRayServer` process. Wrap the worker's
`update_weights_from_ipc(self, ipc_handle, bucket_meta, is_last, ...)` and
`update_weights_from_shm(self, shm_name, bucket_meta, is_last)` methods.
`is_last` closes the full multi-bucket transaction. The gate starts before the
first bucket write and remains closed through the final native refit commit.

The existing ATOM `WeightUpdaterMixin._copy_into_param()` path supplies its
per-write reader/device fence and updates parameter storage in place. The
candidate waits for active caller leases, drains the device at the cold refit
boundary, checks each registered source tensor retains identity and address,
rebuilds only derived layouts, then commits the **explicit next
`refit_generation` supplied by existing worker state**. Tensor `_version` is
only a hot-path staleness check; it does not create or advance the refit
generation. Any update failure, incomplete weight/scale pair, or address
change leaves dispatch fenced. No ATOM source is copied into this package.

The first copy-hook draft was rejected after checking the actual native path:
`refit_main._requantize()` captures an `old_copy` method reference and calls it
for the canonical packed weight and its scale. Wrapping the class's current
`_copy_into_param` would miss these writes. The candidate therefore requires
the existing worker `get_lumen_refit_receipt()` after the native update method
returns. In that refit implementation, a module enters `seen` only after both
weight and scale writes succeed; `_complete()` requires `seen == expected`
before committing and the receipt rejects an uncommitted transaction. The
adapter also checks that the explicit receipt generation equals the pending
generation and its MXFP4 target count equals the worker's expected count
(144 in the reviewed model). The registered QKV/O bindings are a selected
subset of those native targets.

The current local native FINAL source basis is
`work/current-base-probability-outer-v1/native/merged-atom-patch/refit_main.py`,
SHA-256 `7885cb7cbb190b7078768b45e44a3cc3ebbe2a4f06597dbfd81474e580017422`,
and its paired weight recipe source is
`work/current-base-probability-outer-v1/native/merged-atom-patch/quant_main.py`,
SHA-256 `6eb969784d4c2afdffb0aa7e0e45b7a61e92378e659972552b584e7707beda81`.
Both local files exactly match the current native FINAL hashes confirmed by
the parent task. The worker updater source snapshot is
`outputs/atom-sleep-source-v1/atom/rollout/weight_updater.py`, SHA-256
`b599eabcb1d21befec0b087dbc99cbced966b0d613da027757cb3322a019832c`. The
current native FINAL preflight at
`outputs/native-final3-mx-v2-terminal-evidence/merged-atom-patch/native_mxfp4_preflight.py`
(SHA-256 `584a65facfa9298e2d32d50b8b11305e6e57a5ceaed8c0b572d1fcaf0374b490`)
pins that same worker hash. The public ModelRunner source is
`outputs/atom-public-sampling-source-v1/model_engine/model_runner.py`,
SHA-256 `e90102f131bf9b163b33c2cb39fcc478c88bf8d40a063474e86af0a8b59bc07f`.
Opt-in installation hashes the imported worker, refit receipt, quantizer, and
ModelRunner sources and refuses to patch on drift. No runtime source is
embedded or transmitted.

This is a contract for a later overlay, not an installed patch. Before a live
integration, the target checkout must confirm that all model writes for the
worker pass through the named methods, that `is_last` marks the outer native
cycle, that the `generation_getter` returns the existing explicit next
generation, and that the receipt's target count and `seen == expected` gate
still cover each weight/scale pair. If any seam drifts, installation or
commit must be refused.

## Reviewable implementation

`native_caller.py` accepts only the public AITER callables, runtime config
getter, and the existing plain fallback supplied by the host integration. It
keeps a condition-based reader fence around both plain and ASM calls so the
refit transaction cannot open a gap between model-wide writes. It checks
source identity, address, shape, stride, dtype, device, and tensor version on
the call path. `install_worker_refit_hooks()` wraps the worker updater, takes
a worker-local `caller_getter`, the existing explicit `generation_getter`,
and a getter for the native complete-refit receipt. It reads the next
generation at the start of each direct or multi-bucket update and verifies
the committed receipt before the gate opens. Worker, refit, and quantizer
source hashes are pinned to the read-only bases above.
Refit may advance tensor versions but must preserve identity and address.
Derived weight/scale buffers are updated in place when compatible; layout
incompatibility fails closed rather than replacing a live buffer. Initial
registration and every post-refit rebuild synchronize around the derived
shuffles and accumulate their wall time in the bounded caller receipt, so
prepare cost is included when assessing any steady-state benefit.

`native_model_inventory.json` contains canonical names generated offline from
the pinned Qwen3-8B-Base config SHA-256
`3bd01d7ad7a2e203ecbbe84e24087a51c6d2a108ee4bcc42d0016bf49564983a`, whose
reviewed architecture is `Qwen3ForCausalLM`, 36 layers, hidden size 4096,
intermediate size 12288, 32 attention heads, 8 KV heads, and head dimension
128. Four MXFP4 dense projection suffixes come from the current native recipe.
The generated 144 target
names and 72 selected QKV/O names exactly match the saved `online_quant_info`
receipt, which is used only as an independent cross-check. The runtime loader
recomputes the inventory formula and refuses any edited or incomplete list.
`install_native_mxfp4_worker()` is called inside each ModelRunner worker after
model construction. It compares both generated sets with the live worker
model before installing anything. It also
requires the startup receipt to report exactly 144 refit targets; the refit
hook receives this fixed expected count, never a count derived from the same
receipt it later validates. Exactly 36 QKV and 36 O layers must register.
The worker integration supplies existing refit state through
`native_next_refit_generation` and `native_complete_refit_receipt`, and pins
the unchanged `quantize_mxfp4_2d_weight` source. The hook refuses to install if
the worker, native receipt, or quantizer source differs from the reviewed
hashes above.

No source upload, SSH, staging, live worker installation, training, or GPU
execution was performed while preparing this package. The startup adapter
requires the existing RL `sitecustomize.py` path in
`LUMEN_ATOM_NATIVE_CALLER_BASE_SITECUSTOMIZE`; the candidate launch integration
must set that path and prepend this package's `startup/` directory to
`PYTHONPATH`. The runtime source and live target inventories must still pass
the worker's exact hash and set comparisons before any hardware experiment.

The balanced steady experiment's local independently recomputed summary is
`outputs/native-large-m-phase-guard-steady-v1-root-review.json`; its SHA-256
is `6b6c3eed46d3f19ee87f44db8077e5977f469d45540e85d8454c19cec7dc759a`.
