# Native MXFP4 graph FINAL3 candidate

This is a frozen local candidate for a matched three-step FINAL comparison.
At freeze time it has not been copied to rack65, launched, or measured. The
aligned C4 artifacts and original FINAL runner remain unchanged.

## Comparison arms

Both arms use the pinned FINAL base YAML, the same 1–64 CUDA graph capture
sizes, Qwen3-8B, 3 training steps, C1 off, the same data, actor settings, and
the same native attention environment. The existing
`rl2_make_final_config.py` and `rl2_validate_final_config.py` are copied
unchanged and produce/validate the same FINAL config deltas.

- BF16 reference: `RL2_PRECISION=bf16bf16`, `RL2_FINAL=1`,
  `RL2_FINAL_NATIVE_MXFP4_GRAPH=0`, `RL2_ALIGNED_GRAPH=0`, `RL2_C1=0`,
  `RL2_STEPS=3`, `RL2_GRAPH_MAX=64`.
- MXFP4 candidate: `RL2_PRECISION=mxfp4`, `RL2_FINAL=1`,
  `RL2_FINAL_NATIVE_MXFP4_GRAPH=1`, `RL2_ALIGNED_GRAPH=0`, `RL2_C1=0`,
  `RL2_EXCLUDE_LAYER=lm_head`, `RL2_STEPS=3`, `RL2_GRAPH_MAX=64`.

The native MXFP4 arm keeps the existing MXFP4-2D recipe, AITER non-shuffle
GEMM, refit, and lifecycle hooks. It uses OP_ALIGNMENT=0, no C4 aligned graph,
no aligned KV pack, and the same attention flags as the BF16 native reference.
The old clean-main aligned gate is untouched; the new native route uses its
own strict source, parser, public GEMM, lifecycle, startup, and refit checks.

## Evidence gates

The graph observer binds to the pinned `atom.utils.region_graph` source hash.
It records successful capture and replay only after each original call returns,
requires a nonzero segment count for the selected B64 request bucket, and logs
worker PID plus replica. The trainer atomically opens a window immediately
after callback step 1. The FINAL validator requires a B64 replay receipt in
that window from all eight workers, which excludes startup-only graph warmup.
For MXFP4 it also joins each replay PID to the ModelRunner startup and the
first committed 144-target refit generation.

The BF16 and MXFP4 arms use the same graph and receipt instrumentation. The
candidate does not report a speedup; that needs successful matched FINAL runs
and their existing precision gates.

## Execution boundaries

Use the separate reviewed lifecycle gate
`rack65_native_final3_gate.sh` from the launch bundle. It owns the rack lock,
three-sample idle checks, real eight-device KFD smoke and fresh receipt,
container CID cleanup, post-run idle check, and 45,000-second timeout. It
invokes this runner with a unique container name and CID file. The runner also
checks the receipt, image, data, source pins, and fresh output markers. The
gate's `.native-launch-started` marker and `gates/` receipts are expected; the
runner's output guard intentionally leaves them alone.

For the remote rack, stage this bundle and the gate into two separate, empty
roots. Use a new TAG and a root of
`/dev/shm/xdai-rack65-20261124/atom-main-migration-20261118/results/rl2-TAG-rack65`
for each arm. Run the wrapper once per arm:

```bash
bash /dev/shm/xdai-rack65-20261124/atom-main-migration-20261118/results/rl2-TAG-rack65/rack65_native_final3_gate.sh TAG /dev/shm/xdai-rack65-20261124/atom-main-migration-20261118/results/rl2-TAG-rack65 bf16bf16
bash /dev/shm/xdai-rack65-20261124/atom-main-migration-20261118/results/rl2-TAG-rack65/rack65_native_final3_gate.sh TAG /dev/shm/xdai-rack65-20261124/atom-main-migration-20261118/results/rl2-TAG-rack65 mxfp4
```

Replace `TAG` separately on each invocation; run roots cannot be reused because
the gate atomically marks the first attempt. The first command is the BF16
reference; the second is the MXFP4 candidate. Compare only complete runs whose
gate and precision receipts pass. There is no skip-KFD path in this package.
No GPU or SSH action has been performed for this candidate.

The trainer overlay is based on the verified current rack65 source SHA256
`a75c2d6aba7347a799b3f6068550c02570a84350b302ead1aa24e6166d2abd7e`. The
graph-window helper, native refit receipt branch, and two post-step callback
hooks are the only changes relative to that source; existing exclude-parity,
dynamic-filter row/log-prob assembly, validation KV reset, and dynamic refit
target-count logic are retained.
