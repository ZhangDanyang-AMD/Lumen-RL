# Independent Qwen3-8B MXFP4 DAPO17K / AIME2024 path

**Implemented and CPU-prepared at `/dev/shm/xdapo1103`; no GPU/container action. Full canonical files were processed, source identities/counts and normalized exact train/eval disjointness verified. Training has NOT been launched.**

## Confirmed requested change

- Training: DAPO-Math-17K, eight generations per prompt (was four).
- Evaluation: 30 unique AIME2024 problems, eight generations each, after optimizer updates **5 and10** in the existing ten-update horizon.
- No added step1 evaluation: the colleague's step1 log is ambiguous and does not authorize an extra baseline evaluation.
- **Eval temperature remains the existing default0.0 (greedy), not an invented colleague value. Eight generations may be identical; sampling parity is not established.** top_p1/top_k-1 unchanged. The metric is fraction-correct `mean@8`, not best-of-eight.

[Independent config](configs/dapo_qwen3_8b_mxfp4_7gpu_dapo17k_aime.yaml), [preparation script](prepare_dapo17k_aime.py), [explicit launcher](launch_dapo17k_aime.py), [CPU tests](test_dapo17k_aime.py).

## Frozen behavior

Reference `/dev/shm/xlong1103/cold.yaml` was copied read-only on2026-11-03. Actual remote trainer SHA256 `3056724b11f4026165cfc3ca7831c92ecdaa3e367362e35cc61fc66eb0ff9a74` matches previously collected source.

Preserve FSDP2+ATOM, MXFP4 2D/lm_head exclusion, ASM0/PRESHUFFLE0, seven workers, train batch14/gen batch14/micro1, seed/shuffle10086, LR1e-6/warmup0, clipping/TIS/reward/token limits, ten updates, save9 and cold start. Actual Ray scheduler remains **cosine/1000**, despite YAML `constant`: the actor adapter omits the scheduler/horizon fields. Existing numerical/reliability caveats remain. Eight generations produce112 candidate responses per14 prompts before filtering; trajectories/shapes/memory can differ.

The actual Ray loop calls `run_validation` after fresh IPC weight sync at `(step+1)%val_steps==0`. ATOM uses `_ray_vllm_engine` HTTP alias, so this is not a vLLM-only branch. Keep `eval.enabled:false`: that disables the separate callback, not Ray-loop validation. Enabling it adds a second zero-based schedule, including step1. No product patch needed.

Static greedy-n8 review: `_rollout_with_ray_vllm` expands each prompt into eight separate requests before `generate_tokens`; `ATOMRayServer._build_sampling_params` constructs one `SamplingParams` per request without `n`. Thus there is no vLLM greedy `n>1` rejection on this path. Temperature0 maps to greedy ATOM sampling; repeated completions are expected, not eight independently sampled trials. No GPU behavior was tested.

Shared `_extract_prompt_gt` keeps publisher chat messages, `reward_model.ground_truth`, current tokenizer template and existing Answer suffix if missing. Existing math reward normalizes Answer/boxed strings; no silent switch to symbolic math_verify.

## Canonical source pins and preparation policy

- [DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k/tree/65877096c24ffa7abc4e4fa5edb95cf3413a5674): revision `65877096c24ffa7abc4e4fa5edb95cf3413a5674`; `data/dapo-math-17k.parquet`;299,363,855 bytes; SHA256 `534375d6bb8630d22ab46a56e11f2ffec1d288d8f7d04099bc82d68948705941`.
- [AIME-2024](https://huggingface.co/datasets/BytedTsinghua-SIA/AIME-2024/tree/aa49075e24ad594b79fdf0bdcefa735c2181be67): revision `aa49075e24ad594b79fdf0bdcefa735c2181be67`; `data/aime-2024.parquet`;29,619 bytes; SHA256 `12154e38a716d12db5731f9a022ae69a610c4f7d0e0dcc04e902887a686877e7`.

Measured full canonical train file: **1,791,700 rows = 17,917 stable publisher source IDs ×100 exact full-record repeats**. There are17,398 distinct exact prompt texts, not17,917. Initial prompt-based dedup correctly stopped at conflicting labels; audit established stable source IDs. Final preparation preserves all17,917 IDs in first-seen order, removes only identical full-record repeats of the SAME ID, and rejects inconsistent same-ID records. **Seven exact prompts have different published answers across distinct IDs; all are preserved and listed in the manifest, not silently corrected or discarded.** AIME960 rows become30 unique problems; conflicting eval answers would fail. No prompt rewrite, token filtering or preparation shuffle; existing trainer shuffle stays seed10086.

Full-corpus normalized exact train/eval overlap is **zero**, after stripping whitespace and the known publisher wrapper. Overlap would fail preparation, never silently drop train records. This verifies that exact-match gate only, not semantic decontamination of reworded problems. The seven train label conflicts mean this is not a claim of a clean training dataset.

Initial task data discovery found only GSM8K128/easy64; unrelated inaccessible caches were not bypassed. The first staging attempt failed before spawn with EPERM. Subsequently the captain obtained approval for the exact retry, which succeeded: pinned parquets and isolated CPU pyarrow21/cp310 now live under `/dev/shm/xdapo1103-data`. Both downloaded hashes match the pins. CPU preparation and independent verification completed exit0; old data/checkpoints, active run and container were not modified.

## Later CPU preparation and authorized launch

Run preparation on the remote host after pinned canonical files and compatible pyarrow are available. It creates only a NEW short `/dev/shm/<name>` root, copies frozen runtime/Triton cache, writes unique JSONL/config/env/manifests, and never invokes Docker/Ray/GPU. Inputs/old outputs stay read-only. Missing files, bad hashes, counts, overlap or existing output fail.

```text
python3 prepare_dapo17k_aime.py --train-parquet <pinned-file> --aime-parquet <pinned-file> --output /dev/shm/<new-root> --accept-existing-prompt-format
```

Defaults are the confirmed cadence5/n8, preserved temperature0 and unique AIME. The exact publisher/current prompt format must be acknowledged; this is not a claim of colleague template parity. Preparation pins TRAIN_FILE to the new validated DAPO JSONL, so it cannot silently train on the old GSM8K. Bare YAML alone does not validate source identity and should not be launched as a substitute.

The generated `launch.py` is intended **inside the correct existing container**, only after separate authorization and idle/owned-device verification, with `--confirm-idle-owned-gpus`. It never controls Docker, inherits API keys without logging them, verifies prepared files, refuses existing checkpoints/repeated invocation, calls actual trainer main and returns its exit code. Operator must verify container/runtime/environment before launch. No launch was attempted.

## Validation and remaining facts

`python Lumen-RL/examples/DAPO/test_dapo17k_aime.py -v`: **9 tests passed in0.118s**. AST syntax checks and `git -C Lumen-RL diff --check` passed. CPU tests execute actual Ray trigger AST with stand-ins: only updates5/10 evaluate, after IPC sync; cadence0 does not evaluate. Exact config delta test proves other frozen YAML fields unchanged. Stable dedup, conflict/overlap rejection, publisher-wrapper matching, strict string ground truth (None rejected, string zero accepted), and explicit eval selection tests exercise synthetic rows, not full data. Preparation streams training parquet in4096-row batches and retains only unique source IDs rather than materializing1.79M Python row dictionaries. Real prepared bundle verification passed: all162 copied runtime Python files identical to frozen reference; config and environment match the exact allowed delta; prepared file hashes/row counts valid; checkpoint directory empty and no launch marker. No GPU, distributed evaluation or runtime training-import claim. Local evidence is under `results/dapo17k-aime-prepared/{canonical-audit.json,preparation.json,readiness.json,cold.yaml,launch-env.json}` at the workspace root.

Remaining: establish colleague sampling temperature and exact prompt/template if exact parity is desired; clarify whether step1 baseline eval is requested; obtain separate authorization/idle-device checks before training. No cadence/eval-n/data-materialization decision is missing. Later, inside the correct existing container only: `python3 /dev/shm/xdapo1103/launch.py --confirm-idle-owned-gpus`. This command has NOT been run.
