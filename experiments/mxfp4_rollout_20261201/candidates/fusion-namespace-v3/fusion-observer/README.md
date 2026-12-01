# Qwen3 M64 fusion model observer

This package is a verify-only runtime observer for the frozen M64 candidate in
`work/lumen-m64-fused-rms-gateup-v1`. The startup adapter calls
`fusion_model_observer.install()` only when `M64_FUSION_OBSERVER=1` and
`M64_FUSION_RUN_MODE=verify`.

The observer reuses the already-installed `precision_pair_observer` import
callbacks. It does not add a second import finder. After the real model load it
checks the pinned Qwen3 Base config, all 36 `post_attention_layernorm` to
`gate_up_proj` weak-reference pairs, the frozen candidate source, and the
public AITER wrapper source.

During capture of ATOM's real `ReqGraph` key `[64, 0]`, it retains GPU owners
for the fused producer output and a same-input split RMSNorm â†’ AITER activation
quantization â†’ existing MXFP4 GEMM reference. It writes no tensor values and
does no CPU tensor read during capture. After the real request replay returns,
it synchronizes and compares only the first timed replay in the frozen
context (`context2048_timed_1`). A missing capture, a
missing layer, a dispatch mismatch, a non-finite BF16 output, or any unequal
payload, scale, norm, residual, or gate-up GEMM fails closed.

Events and the aggregate JSON receipt go to writable paths outside this
read-only package:

- `M64_FUSION_EVENT_DIR=/cbp/fusion-events`
- `M64_FUSION_RESULT=/cbp/fusion-correctness.json`
- `M64_FUSION_OBSERVER_ROOT=/diagnostic/fusion-observer`
- `NATIVE_MXFP4_MODEL_GATE_PHASE_FILE=/cbp/model-gate-phase.txt`

Validate the aggregate receipt with:

```bash
python3 /diagnostic/fusion-observer/validate_model_receipt.py --input /cbp/fusion-correctness.json
```

The verify arm performs reference kernels and synchronization after replay, so
its request elapsed times have no performance qualification. Performance
measurement must come from the separate observer-off fusion and baseline
processes. Local CPU tests cover receipt rejection, paired module ownership,
pointer binding from producer pair to the actual consumer call, phase mapping,
and reuse of the existing observer finder. They do not qualify GPU arithmetic
or graph capture; only a successful real-model receipt can do that.
