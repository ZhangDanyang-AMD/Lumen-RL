# Freeze validation — 2026-12-01

The assembled experiment tree passed **108 standard-library CPU tests** in ten isolated suites and **20 additional pytest checks** against the frozen runtime base. The parent independently checked **485 copied-file hashes** and compiled **400 Python source files** without imports or bytecode output. This is source/CPU validation; no GPU run of the relocated repository tree was performed.

| Suite | Passed |
| --- | ---: |
| Native route and graph receipts | 9 |
| FINAL paired acceptance, idle and KFD contracts | 21 |
| Checkpoint independent recovery | 15 |
| Gate-up binding/startup | 17 |
| Fusion outer contract | 9 |
| Fusion startup/CPU event isolation | 11 |
| Triad A/B schedule | 7 |
| Triad C outer contract/static rendezvous | 8 |
| Triad reducer | 3 |
| Deferred token/drain regression using pinned ATOM method | 8 |
| Runtime base KV mapping, preflight, C1 no-fallback, weight-sync session and GPU identity mocks | 20 |

Reproduce the first ten suites from this directory with:

```bash
python -B validate_freeze.py
```

For the additional base tests, add `runtime-base` to `PYTHONPATH`, install pytest and NumPy, and run from `runtime-base`:

```bash
python -B -m pytest -p no:cacheprovider -q \
  tests/unit/atom_patch/test_atom_patch_kv_pack_cpu.py \
  tests/unit/atom_patch/test_preflight_cpu.py \
  tests/unit/atom_patch/test_c1_no_fallback_cpu.py \
  tests/unit/atom_patch/test_atom_weight_sync_session_cpu.py \
  tests/unit/atom_patch/test_smci_gpu_identity_cpu.py
```

The first assembled-tree validation exposed missing historical fixtures in FINAL acceptance tests. The exact fixtures were packaged, and only three test fixture lookup paths were relocated. The subsequent complete run passed; runtime code and assertions were unchanged. Both original and frozen test hashes are recorded in `SOURCE-PROVENANCE.json`.

Model numerical and timing evidence predates this source organization and is attributed separately in README/evidence. Full dependency import tests, full repository tests, full training/actor GPU tests, triad B/C GPU reruns and step50 cross-evaluation are not claimed as passing. The existing image/runtime dependencies remain necessary.

Git whitespace inspection reports pre-existing whitespace in byte-preserved historical files. These were retained to preserve measured source hashes; new release text was checked separately. Staged Git blob IDs were independently matched to every frozen file, including fixtures normally hidden by the host gitignore. The local .gitattributes disables newline conversion for the snapshot.
