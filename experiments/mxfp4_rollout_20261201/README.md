# MXFP4 rollout experiment freeze — 2026-12-01

This branch freezes the current research code and completed measurements. It is **not a performance-qualified release**. The target remains at least 1.2× the actual graph-replay BF16 rollout with the original FINAL settings, acceptable quality, and complete lifecycle receipts.

Repository: `https://github.com/ZhangDanyang-AMD/Lumen-RL`
Branch: `dev/mxfp4-rollout-freeze-20261201`
Host repository base: `785c91df0cdc8ea684913d68c17a04d6a32d89f0`

## Code entry points

The experiment code is in **this directory**, not the host repository's top-level `lumenrl/`. The host tree is preserved to avoid mixing an older checkout with the measured runtime. Nothing here is enabled by importing the host package.

| Path | Purpose and qualification |
| --- | --- |
| `runtime-base/lumenrl/` | Exact 196-file source/test collection from rack65 `code/Lumen-RL-final`; original hashes are in `runtime-base/release-source-manifest.json`. This is the base before the run overlay. |
| `native-final3/overlay/` | Native FINAL3 bundle overlay: graph observation, native AITER preflight/import compatibility, refit and trainer. Bundle checksum identity matches the v4 pin; the hash read does not verify runtime imports. |
| `native-final3/merged-atom-patch/` | Complete deployed ATOM integration patch directory; preserve it together with the overlay. |
| `native-final3/final-base-longrun.yaml` | Frozen FINAL base configuration; the generator produces each arm's three-step config. |
| `native-final3/run_native_mxfp4_final3_rack65.sh` | Historical, host-specific inner launcher with source/image/precision checks. Use the paired outer resource gate, not this script alone. |
| `final-pair-gate/` | Matched BF16/MXFP4 outer gate and acceptance reducer; requires shared lock, aggregate idle, fresh eight-device KFD receipt and owned-container cleanup. |
| `candidates/fusion-namespace-v3/` | Complete measured fusion adapter/runner package. Numerically qualified; not promoted for performance. |
| `candidates/gateup-binding-v3/` | Measured gate-up binding repair source/tests; an incremental adapter, not a standalone deployment package. Not promoted. |
| `diagnostics/triad-ab-deferred-drain/` | A/B observer and deferred-token B fix; CPU checked, B GPU rerun pending. |
| `diagnostics/triad-c-static-rdzv/` | Actor runner using static loopback rendezvous; CPU rendezvous checked, actor GPU rerun pending. |
| `diagnostics/triad-reducer/` | Frozen-token A/B/C comparison reducer. No complete measured triad exists yet. |
| `checkpoint-recovery/` | Read-only CPU recovery verifier for the specific BF16 FINAL50 v11 inventory failure. |
| `SOURCE-PROVENANCE.json` | Every copied file's original workspace-relative path, size and SHA-256. Three CPU tests have only fixture-path relocation, recorded with original and frozen hashes. Other historical files are byte-preserved, including dated README text. New release documentation/validator and this provenance file are covered by `FROZEN-FILES.sha256`; that checksum file excludes itself. This README gives the current interpretation. |

## Precision and defaults

Keep **32×32 weight quantization, with only `lm_head` BF16** on the native main path. Historical P additionally excludes `down_proj` and must be reported separately. The 1×32 study does not replace the training recipe. Fusion and gate-up candidates remain opt-in and separate from the native FINAL path. New GPU operators belong to AITER; this freeze adds no kernels to Lumen-RL.

The original FINAL uses Qwen3-8B-Base, TP1/DP8, train batch 512, generation batch 96, G=16, response cap 20480, total length 21504, natural EOS, DAPO, learning rate 1e-6 and graph capture sizes 1–64. Read the YAML for the complete configuration. Fixed-length B64/context2048/output256 measurements below are diagnostic workloads, not FINAL substitutes.

## Completed experiments

| Experiment | Result | Decision |
| --- | --- | --- |
| Gate-up model ABBA v3 | One ABBA: baseline/candidate 1.009192×; repeated-arm variation larger than the gain. | Not promoted; no stable acceleration established. |
| RMSNorm + MXFP4 activation quant fusion namespace v3 | 36 layers × five comparisons = 180 byte-equal checks; all four output token hashes agree. A1/B1/B2/A2 medians 3381.495/3502.022/3417.166/3491.069 ms; combined 0.993262×. | Numerical pass; no stable speedup. Pair directions differ, no independent clock/A-A qualification. |
| Native FINAL3 v4 versus graph BF16 | Steps 2–3: raw completed-output rate 2.43583×, logged retained-token rate 0.30545×, target-capped effective-group rate 0.02503×. | Different natural workloads; sampled-token KL and lifecycle gates fail. Overall acceptance false. |
| SMCI BF16 FINAL50 v11 | 50 callbacks, eight ranks completed update 50; step50 model/optimizer/extra/controller/RNG independently CPU-loaded, 26 file hashes stable before/after. | Checkpoint verified. Original wrapper exit10 remains; sampled signed-KL gate failed on 8/50 steps, so KL qualification remains false. |

Fusion completed at 2026-12-01 07:15:49 UTC. Its verify and four timing arms all have exit/cleanup/post-idle zero. Small differences from a single ABBA do not establish significant improvement or regression. These candidate timings compare MXFP4 with MXFP4, not BF16.

The BF16 wrapper failed during host inventory because a root-owned diagnostic snapshot could not be stat'ed. Separate read-only CPU recovery succeeded; it does not rewrite the original failure. Do not restart the completed training run. The validation-following steps 11/21/31/41 show k3 spikes; temporal association alone does not establish a cause.

## Runtime identity and reproduction limits

Native FINAL image: `sha256:7e88217bda74072f418157e6f637726030df36537a81209c26b6691971a0b888`. Lumen runtime tree pin: `3ad4a11a8f8d440e0ef45ed5e8b39cd6f42b8729fc22c9709a77998a6f86e85c`. Actual imported roots were `/runtime/src` (Lumen), `/app/aiter-test` (AITER), and `code/ATOM-main-456ba2a` (ATOM). BF16 FINAL50 used image `sha256:03f01e2ac1e94913e448025fa866f4925e34002a269878779e434bc793215e7f`.

The host repository's submodule pins are inherited historical metadata, **not a reconstructed lockfile for these runs**. Complete Lumen/ATOM/AITER runtime trees, images, model/data, host configuration, startup bootstrap and caches are not redistributed here. Partial dependency source receipts are under `dependencies/`; they do not establish complete dependency provenance. This is an auditable source freeze for the existing pinned environment, not a standalone clone-and-run distribution.

The native bundle checksum file has SHA-256 `b0ac665474b3932ccd51cf025c1621c25d4836d3deb8716858447d4817fcf662`, matching the explicit v4 deployed checksum-file pin. The trainer is `219d64426625d77c7a360b4ec9ee2d607f671190efa6f9eafd617211174bd6cd`. The v4 hash read alone does not prove runtime import or dispatch; its flags remain false. The original v2 README describes preparation before execution and is retained only as historical source.

For a source-only inspection tree, copy `runtime-base/lumenrl` to a **new** directory, replace its `engine/inference/atom_patch` directory with `native-final3/merged-atom-patch`, then overlay `native-final3/overlay/lumenrl`. Do not overwrite an existing production checkout. The historical launcher performs the container mount layout in its pinned host environment. Before future execution, revalidate host paths, runtime/source pins and all resource gates; the freeze does not launch anything.

## Local validation

Run `python -B validate_freeze.py` from this directory. It checks copied-file hashes, Python syntax and selected CPU contract/regression suites in isolated subprocesses. It uses standard-library tests; runtime-base pytest checks additionally need NumPy and pytest. See `VALIDATION.md` for the actual results and limitations. No GPU rerun of the newly organized tree was performed.

## Outstanding work

1. Complete triad B/C GPU reruns and A−B/B−C/A−C decomposition. A succeeded; old B failed deferred output handling and old C failed hostname rendezvous. Preserve those failure receipts. B's final drain at the real termination boundary still needs GPU validation.
2. Run step50 precision cross-evaluation. The authorized historical BF16/P input package is staged on SMCI but not evaluated. The consumer must explicitly handle the independently recovered checkpoint status without changing the original exit10 to success. Full 3×2 results remain incomplete.
3. Resolve rollout quality, loss/gradient and local tail-error attribution. The k3 timing association is a lead, not a root cause.
4. Achieve a quality-qualified end-to-end speedup versus actual graph-replay BF16 with the original FINAL settings. No candidate in this freeze satisfies that goal.

Raw model/checkpoint/tensor/token/logit files are excluded. The separately authorized historical 512-row BF16 batch remains in the local research workspace and is not committed. The full human-readable error report and task ledger remain local; selected aggregate evidence is included here.
