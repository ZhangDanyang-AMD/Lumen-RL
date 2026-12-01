# SMCI BF16 FINAL50 v11 checkpoint recovery verifier v1

This is a separate recovery tool for one observed failure only: the pinned
`bf16-final50-smci-v11-20261201` runner exited 10 because the post-run snapshot
inventory process could not traverse `diag/latest/rank-00/latest_update.pt`.
It does not edit the frozen v11 runner, verifier, original receipts, or training
run. The normal v11 verifier continues to reject nonzero exits.

The tool accepts only byte-pinned diagnostic and post-exit observation files,
the root-only CPU recovery receipts, matching live `run-status.json` and
`wrapper-exit.json`, and these exact
conditions: inventory exit 1; one rank-00 `PermissionError`; wrapper exit 10
with cleanup checked and NUMA unchanged; complete step-50 updates on all eight
ranks; zero observed error markers; and passing post-exit eight-device idle
gates. It compares the 25 checkpoint paths and byte sizes with the diagnostic,
then uses the frozen v11 CPU verifier to check the complete Ray checkpoint,
including controller, model, optimizer, scheduler, RNG, serialization, and
before/after SHA-256 stability.

The JSON output status is `checkpoint_independently_verified`. It explicitly
records runner exit 10 and says that the recovery report does not replace the
runner outcome. The report is written to a separate output mount; writing
inside the run root is rejected. It also preserves the rebuilt summary's
`all_steps_kl_within_limit=false` and sets `kl_qualification.qualified=false`;
that KL result does not determine whether checkpoint contents pass.

## Required isolated execution

Use the pinned v11 image already present on SMCI. Do not pull, restart training,
change permissions, or give this verifier GPU devices. Bind the original run
and the evidence read-only and provide a separate writable directory for the
report. Run as container root so it can read the root-owned checkpoint files.
The program checks that `/dev/kfd` and `/dev/dri` are absent and that CUDA,
HIP, and ROCr visible-device variables are explicitly empty or set to `-1`.

Example on the SMCI host after staging this directory at the probe path and
creating a separate writable report directory:

```bash
RUN_ROOT=/data2/xdai/bf16-final50-resume-20261201/results/run-bf16-final50-smci-v11-20261201
IMAGE=03f01e2ac1e94913e448025fa866f4925e34002a269878779e434bc793215e7f
PROBE_DIR=/data2/xdai/bf16-final50-resume-20261201/stage/independent-checkpoint-recovery-v1
RECOVERY_EVIDENCE_DIR=/data2/xdai/bf16-final50-resume-20261201/results/v11-postexit-cpu-recovery-20261201
REPORT_DIR=/data2/xdai/bf16-final50-resume-20261201/results/v11-checkpoint-recovery-report

docker run --rm --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges \
  -e CUDA_VISIBLE_DEVICES= -e HIP_VISIBLE_DEVICES= -e ROCR_VISIBLE_DEVICES= \
  -e NVIDIA_VISIBLE_DEVICES=void \
  -e PYTHONDONTWRITEBYTECODE=1 \
  --mount type=bind,src="$RUN_ROOT",dst="$RUN_ROOT",readonly \
  --mount type=bind,src="$PROBE_DIR",dst=/probe,readonly \
  --mount type=bind,src="$RECOVERY_EVIDENCE_DIR",dst="$RECOVERY_EVIDENCE_DIR",readonly \
  --mount type=bind,src="$REPORT_DIR",dst=/out \
  --entrypoint /usr/bin/env "$IMAGE" /usr/bin/python3 -B /probe/recover_checkpoint_v1.py \
    --run-root "$RUN_ROOT" \
    --diagnostic /probe/evidence/smci-v11-postexit-diagnostic-20261201.json \
    --observation /probe/evidence/smci-final50-v11-observation-20261201T064054Z.json \
    --cpu-recovery-evidence-dir "$RECOVERY_EVIDENCE_DIR" \
    --report /out/smci-v11-independent-checkpoint-recovery-v1.json
```

Review the report before using the checkpoint. A successful checkpoint report
does not state that the runner exited successfully, and it is not a replacement
for a missing `rl2-summary.json`.

## Files

- `recover_checkpoint_v1.py`: strict failure-evidence gate and external report writer.
- `verify_checkpoint_v11_reference.py`: byte-preserved copy of the frozen v11 CPU verifier.
- `test_recovery_v1.py`: synthetic acceptance and fail-closed tests.
- `evidence/`: pinned local copies of the original diagnostic/observation and the seven downloaded post-exit CPU receipts. `PACKAGE_FILES.sha256` covers each copy. The remote post-exit output directory is also mounted read-only so the verifier can read the root-owned `snapshot-inventory.root.json` directly; that file was not copied to the local package.

## Cross-evaluation consumer change required

The existing v11 cross-evaluation checkpoint gate accepts only the original
`status="verified"` report with runner exit 0. Keep that behavior intact. A
separate consumer change is required before this recovery report can authorize
cross-evaluation. It must explicitly accept only:

- `status="checkpoint_independently_verified"`;
- `training_outcome.runner_final_exit_code=10` and
  `runner_final_exit_code_0_observed=false`;
- `recovery_basis.reason="snapshot_inventory_rank00_permission_denied"`;
- passing reconstructed execution-contract receipts, rebuilt summary, root
  inventory, and full checkpoint contents with stable hashes;
- `kl_qualification.qualified=false`, preserved as a failed KL qualification.

This branch may admit the independently verified checkpoint contents while
keeping KL-based qualification false. It must never reinterpret runner exit 10
as a successful runner exit or allow a different nonzero exit through the
recovery branch.
