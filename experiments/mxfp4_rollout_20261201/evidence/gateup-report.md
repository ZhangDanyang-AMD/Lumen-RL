# Gate-up MXFP4 model ABBA configuration comparison

This is a diagnostic comparison of default MXFP4 GEMM (A) and the source-pinned gate-up candidate configuration (B). It does not measure BF16 acceleration and 不代表 BF16 加速。

- Workload: context 2048, B64, fixed 256 output tokens per request.
- Order: A1 → B1 → B2 → A2; three timed requests per arm after one warmup.
- Aggregation: median of each arm's three timed wall measurements, then average A1/A2 and B1/B2.
- Statistical unit: one ABBA block (n=1); no confidence interval is available.

| Arm | Configuration | Timed wall samples (ms) | Median wall (ms) |
|---|---|---:|---:|
| A1 | default MXFP4 | 3289.966, 3295.825, 3292.988 | 3292.988 |
| B1 | candidate MXFP4 | 3281.651, 3284.617, 3285.421 | 3284.617 |
| B2 | candidate MXFP4 | 3235.260, 3229.338, 3243.141 | 3235.260 |
| A2 | default MXFP4 | 3286.821, 3284.377, 3292.415 | 3286.821 |

Mean-pair wall time: A default = 3289.905 ms; B candidate = 3259.938 ms.
Candidate speedup over default MXFP4: **1.0092×** (A wall / B wall).
Matched contrasts: A1/B1 = 1.0025×; A2/B2 = 1.0159×.
Both contrasts favor B: **True**.

## Dispatch and run evidence

A1/A2 candidate dispatches are disabled; B1/B2 receipts must show actual source-pinned candidate dispatch at M=1, 8, 32, and 64. All arms passed the worker, resource, cleanup, and clock-receipt gates.

The request windows were checked for A1/B1/B2/A2 order. Clock evidence is observational and is not a lock-frequency qualification:

| Arm | All timed clock windows covered | Clock locked |
|---|---:|---:|
| A1 | True | False |
| B1 | True | False |
| B2 | True | False |
| A2 | True | False |

## Scope and limits

The reported ratio compares default MXFP4 with candidate MXFP4; it is not a BF16 speedup. The synthetic fixed-length ignore_eos workload does not measure natural EOS (自然 EOS) or BF16. One ABBA block has no independent-run confidence interval. No training update, reward, actor/rollout agreement, or FINAL acceptance was tested. The report is descriptive and is not paper-ready evidence for a production throughput claim.
