from __future__ import annotations

import json
import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path

import acceptance
from acceptance import compare_runs


GRAPH_SHA = "fcc3110bc78b7a9ce42931833326f7de0129942f2b3c7b03fad05fc83fe67938"
IMAGE = "sha256:7e88217bda74072f418157e6f637726030df36537a81209c26b6691971a0b888"
RUNTIME_SHA = "3ad4a11a8f8d440e0ef45ed5e8b39cd6f42b8729fc22c9709a77998a6f86e85c"
LAUNCHER_SHA = "79ca49577cbbbf4fb139e03bf0e440b58348786e7431a369038c1ee98d0a01fd"
BASE_REFIT_SHA = "678abbffc5cf69f9d58b940b107823d844c05170db050f6a08a31bba932f6831"
REPO_ROOT = Path(__file__).resolve().parent / "fixtures/archive"
PACKAGE_ROOT = REPO_ROOT / "outputs/native-mxfp4-final3-candidate-v1"
OVERLAY_ROOT = PACKAGE_ROOT / "overlay/lumenrl/engine/inference/atom_patch"
BASE_REFIT_FIXTURE = Path(__file__).resolve().parent / "fixtures/base_refit_main.py"
PROVENANCE_MANIFEST = REPO_ROOT / "outputs/native-final3-mx-v2-live-provenance/source-and-policy.sha256"
PROVENANCE_RUN_ROOT = (
    "/dev/shm/xdai-rack65-20261124/atom-main-migration-20261118/results/"
    "rl2-native7e-mx-final3-20261129-v2-rack65"
)
BASE_PATCH_NAMES = (
    "__init__.py", "aiter_main_compat.py", "aligned_graph.py", "aligned_kv_pack.py",
    "aligned_paged_attention.py", "alignment_main.py", "decode_profile.py", "install.py",
    "lifecycle_main.py", "preflight.py", "quant_main.py", "refit_main.py",
)


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, str):
        path.write_text(value, encoding="utf-8")
    else:
        path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def _digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _digest_file(path: Path) -> str:
    return _digest_bytes(path.read_bytes())


def _prepare_v2_package(root: Path, arm: str, root_id: str, metadata: str,
                        source_digest: str) -> None:
    """Build a local v2-shaped fixture with the exact pinned overlays and receipt contracts."""
    shutil.copytree(PACKAGE_ROOT, root, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))

    runner = root / "run_native_mxfp4_final3_rack65.sh"
    runner_text = runner.read_text(encoding="utf-8")
    assert _digest_file(runner) == acceptance.ORIGINAL_RUNNER_SHA256
    native_names = tuple(acceptance.OVERLAY_PINS)
    for index, name in enumerate(native_names):
        line = (f'    -v "$RUN_ROOT/overlay/lumenrl/engine/inference/atom_patch/{name}:'
                f'$LUMENRL/lumenrl/engine/inference/atom_patch/{name}:ro"\n')
        assert runner_text.count(line) == 1
        replacement = ('    -v "$RUN_ROOT/merged-atom-patch:$LUMENRL/'
                       'lumenrl/engine/inference/atom_patch:ro"\n' if index == 0 else "")
        runner_text = runner_text.replace(line, replacement)
    assert runner_text.count("    common_hashes=(\n") == 1
    runner_text = runner_text.replace(
        "    common_hashes=(\n",
        '    common_hashes=(\n      "$RUN_ROOT/DEPLOYMENT_REPAIR.json" "$RUN_ROOT/SHA256SUMS"\n',
    )
    runner.write_text(runner_text, encoding="utf-8", newline="\n")
    assert _digest_file(runner) == "6e4225fbee8fe984944f53528032b346016b1c4b4f5c2df426fafc6065ca79d1"

    merged = root / "merged-atom-patch"
    merged.mkdir()
    source_files = {}
    for name in BASE_PATCH_NAMES:
        destination = merged / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if name == "refit_main.py":
            shutil.copyfile(BASE_REFIT_FIXTURE, destination)
        else:
            destination.write_bytes(f"synthetic v2 source fixture: {name}\n".encode())
        source_files[name] = _digest_file(destination)
    assert source_files["refit_main.py"] == acceptance.BASE_REFIT_SHA256

    for name in native_names:
        shutil.copyfile(OVERLAY_ROOT / name, merged / name)
    merged_files = {p.relative_to(merged).as_posix(): _digest_file(p)
                    for p in sorted(merged.rglob("*")) if p.is_file()}
    receipt = {
        "repair": "mount complete atom_patch directory over existing RO directory target",
        "model_overlay_bytes_changed": False,
        "original_source_modified": False,
        "source_root": "/fixture/source/atom_patch",
        "source_files": source_files,
        "original_runner_sha256": acceptance.ORIGINAL_RUNNER_SHA256,
        "repaired_runner_sha256": _digest_file(runner),
        "merged_files": merged_files,
    }
    _write(root / "DEPLOYMENT_REPAIR.json", receipt)

    def package_files():
        return sorted(p for p in root.rglob("*") if p.is_file()
                      and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")
                      and p.name not in ("SHA256SUMS", "DEPLOY_SHA256SUMS", "train-config.yaml"))

    files = package_files()
    (root / "SHA256SUMS").write_text(
        "".join(f"{_digest_file(path)}  {path.relative_to(root).as_posix()}\n" for path in files),
        encoding="utf-8",
    )
    files = package_files()
    (root / "DEPLOY_SHA256SUMS").write_text(
        "".join(f"{_digest_file(path)}  {path.relative_to(root).as_posix()}\n"
                for path in [*files, root / "SHA256SUMS"]),
        encoding="utf-8",
    )
    # Runtime generates this arm-specific config after the staged package manifests.
    (root / "train-config.yaml").write_text(
        f"# synthetic arm config for {arm}\ntrainer:\n  precision: {arm}\n", encoding="utf-8")
    manifest_lines = [metadata]
    native_labels = {
        f"overlay/lumenrl/engine/inference/atom_patch/{name}" for name in native_names
    }
    for line in PROVENANCE_MANIFEST.read_text(encoding="utf-8").splitlines()[1:]:
        digest, label = line.split("  ", 1)
        if label.startswith(PROVENANCE_RUN_ROOT + "/"):
            relative = label[len(PROVENANCE_RUN_ROOT) + 1:]
            if relative in native_labels and arm != "mxfp4":
                continue
            staged_path = root / Path(relative)
            if not staged_path.is_file():
                raise AssertionError(f"fixture lacks source-manifest package member {relative}")
            digest = _digest_file(staged_path)
            label = f"{root_id}/{relative}"
        elif label.endswith("/code/ATOM-main-456ba2a/atom/config.py"):
            digest = source_digest
        manifest_lines.append(f"{digest}  {label}")
    (root / "source-and-policy.sha256").write_text("\n".join(manifest_lines) + "\n",
                                                    encoding="utf-8")


def make_run(root: Path, arm: str, *, kl=0.0005, partial=False, missing_rollout_tokens=False,
             wrong_rollout_tokens=False, source_digest="a" * 64) -> Path:
    root.mkdir(parents=True)
    precision = "mxfp4" if arm == "mxfp4" else "bf16bf16"
    config_arm = "mxfp4" if arm == "mxfp4" else "bf16"
    root_id = f"/rack/results/rl2-test-{arm}-rack65"
    meta = (
        f"precision={precision} steps=3 lumenrl=Lumen-RL-final c1=0 aligned_graph=0 "
        "extra= actor_profile_call= runtime_src=/dev/shm/runtime static_dispatch=0 "
        "capture_max=32 reshard_after_forward=true train_global_batch_size=14 "
        "triton_cache_seed=none max_token_len_per_gpu=5120 sets=none timeout_s=22000 "
        "actor_update_timeout_s=5000 final=1 graph_max=64 actor_hwq=none"
    )
    _prepare_v2_package(root, arm, root_id, meta, source_digest)
    gate = root / "gates" / "20261130T000000Z-42"
    _write(gate / "rl2step.stdout.log",
           f"FINAL_CONFIG_VALID arm={config_arm} steps=3 graph_max=64 lm_head_bf16={arm == 'mxfp4'}\n")

    steps = []
    for step in (1, 2, 3):
        row = {
            "step": step,
            "step_s": 100.0,
            "rollout_gen_s": 10.0,
            "actor_update_s": 50.0,
            "rollout_corr/kl": kl,
            "kl_within_limit": abs(kl) <= 1e-3,
            # This is deliberately different and must never be the speed numerator.
            "trained_rows_tokens": 999_999 if arm == "bf16bf16" else 1,
            "rollout_requests": 32,
            "filter_generated_groups": 2,
            "generations_per_group": 16,
        }
        if step in (2, 3) or step == 1:
            if not (missing_rollout_tokens and step == 2):
                row["rollout_output_tokens"] = {
                    "bf16bf16": {1: 160, 2: 1600, 3: 1280},
                    "mxfp4": {1: 160, 2: 2880, 3: 2560},
                }[arm][step]
                if wrong_rollout_tokens and step == 2:
                    row["rollout_output_tokens"] += 1
        steps.append(row)
    if partial:
        steps.pop()
    _write(root / "rl2-summary.json", {
        "status": "RL_SHORT_RUN_VALID",
        "requested_steps": 3,
        "kl_definition": "selected (sampled) token only; signed token-weighted mean",
        "kl_abs_limit": 1e-3,
        "steps": steps,
    })

    replicas = {
        str(i): {"pid": 1000 + i, "phase": "decode", "segments": 2,
                 "successful_replay_count": 2, "window": "post_step1"}
        for i in range(8)
    }
    graph = {"schema": "rl2-native-graph-receipts/v2", "selected_key": [64, 0],
             "region_graph_sha256": GRAPH_SHA, "replay_window": "after_callback_step_1",
             "replicas": replicas}
    if arm == "mxfp4":
        graph["post_refit"] = {"rank_count": 8, "generation": 1, "targets_per_rank": 144,
                               "pids": {str(i): 1000 + i for i in range(8)}}
    _write(root / "native-graph-receipts.json", graph)

    _write(gate / "owned-exit-receipt.json", {
        "schema": "rl2-final-native-owned-exit/v1", "status": "passed", "tag": f"test-{arm}",
        "comparison_class": "aggregate_idle_pair_candidate",
        "performance_pair_accepted": False,
        "idle_gate_schema": acceptance.IDLE_GATE_SCHEMA,
        "kfd_helper_sha256": acceptance.KFD_HELPER_SHA256,
        "run_root": root_id, "wrapper_exit_code": 0, "kfd_exit_code": 0,
        "kfd_cleanup_exit_code": 0, "runner_exit_code": 0, "post_idle_exit_code": 0,
        "owned_cleanup_exit_code": 0, "image_id": IMAGE, "launcher_sha256": LAUNCHER_SHA,
        "runtime_tree_sha256": RUNTIME_SHA,
        "container_ids": {"kfd": "a" * 64, "training": "b" * 64},
    })
    _write(gate / "launcher.sha256", LAUNCHER_SHA + "\n")
    _write(gate / "runtime-tree.sha256", RUNTIME_SHA + "\n")
    _write(gate / "kfd-helper.sha256", acceptance.KFD_HELPER_SHA256 + "\n")
    idle_rows = [
        {"schema": acceptance.IDLE_GATE_SCHEMA, "phase": phase, "sample": sample, "status": "pass",
         "idle_gate_mode": "aggregate_only", "shared_process_inspection_performed": False,
         "devices": [{"gpu": i, "utilization_pct": 0, "vram_used_bytes": 0} for i in range(8)],
         "command_exit_codes": {"rocm_smi_state": 0, "rocm_smi_clocks": 0},
         "clock_snapshot": "GPU clocks snapshot", "timestamp_utc": "2026-11-30T00:00:00Z"}
        for phase in ("before-kfd", "before-workload", "after-workload")
        for sample in (1, 2, 3)
    ]
    for phase in ("before-kfd", "before-workload", "after-workload"):
        _write(gate / f"gpu-idle-{phase}.jsonl",
               "".join(json.dumps(row) + "\n" for row in idle_rows if row["phase"] == phase))
    _write(gate / "kfd-preflight.json", {
        "status": "pass", "skip_used": False, "image_id": IMAGE, "host": "rack65-6",
        "timestamp_utc": "2026-11-30T00:00:00Z",
        "device_count": 8, "gpu_smoke_kernel_sums": [136] * 8,
    })
    _write(root / "start-utc.txt", "2026-11-30T00:00:10Z\n")
    log = []
    per_request = {
        "bf16bf16": {1: 5, 2: 50, 3: 40},
        "mxfp4": {1: 5, 2: 90, 3: 80},
    }[arm]
    for step in (1, 2, 3):
        log.append(f"[step {step - 1}] filter_groups round 1: kept 2/2 prompt groups (total 2/2)")
        for _ in range(32):
            log.append(f"Request req finished with reason stop. Input tokens: 100, output tokens: {per_request[step]}")
        log.append(f"callbacks: step={step} timing/step_s=100 timing/gen_s=10 timing/train_s=50 rollout_corr/kl={kl}")
    log.extend(("Request trailing finished with reason stop. Input tokens: 1, output tokens: 999",
                "LumenRL finished"))
    _write(root / "train.log", "\n".join(log) + "\n")
    return root


class NativeFinal3AcceptanceTests(unittest.TestCase):
    def test_weighted_rate_uses_actual_rollout_output_tokens_not_kept_row_rate(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mxfp4 = make_run(base / "mx", "mxfp4")
            bf16 = make_run(base / "bf", "bf16bf16")
            report = compare_runs(mxfp4, bf16)
            self.assertEqual(_digest_file(mxfp4 / "SHA256SUMS"),
                             _digest_file(bf16 / "SHA256SUMS"))
            self.assertNotIn("train-config.yaml",
                             acceptance._parse_checksum_file(mxfp4 / "SHA256SUMS")[0])
            self.assertIn("/train-config.yaml",
                          (mxfp4 / "source-and-policy.sha256").read_text(encoding="utf-8"))
            self.assertEqual(report["speed"]["mxfp4"]["output_tokens"], 5440)
            self.assertEqual(report["speed"]["bf16bf16"]["output_tokens"], 2880)
            self.assertEqual(report["speed"]["mxfp4"]["generation_seconds"], 20.0)
            self.assertAlmostEqual(report["speed"]["mxfp4"]["tokens_per_second"], 272.0)
            self.assertAlmostEqual(report["speed"]["ratio"], 5440 / 2880)
            self.assertEqual(report["raw_rollout_accounting"]["mxfp4"]["trailing_pending"]["requests"], 1)
            self.assertTrue(report["lifecycle"]["mxfp4"]["passed"])
            self.assertTrue(report["graph_proof"]["mxfp4"]["passed"])
            self.assertTrue(report["identity"]["passed"], report["identity"]["reasons"])
            self.assertEqual(
                report["identity"]["config_validation"]["mxfp4"]["config_sha256"],
                _digest_file(mxfp4 / "train-config.yaml"),
            )
            self.assertIn("launcher provenance", report["identity"]["launcher_metadata_note"])
            self.assertTrue(report["overall_accepted"])

    def test_rejects_partial_three_step_run(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mxfp4 = make_run(base / "mx", "mxfp4", partial=True)
            bf16 = make_run(base / "bf", "bf16bf16")
            report = compare_runs(mxfp4, bf16)
            self.assertFalse(report["lifecycle"]["mxfp4"]["passed"])
            self.assertFalse(report["overall_accepted"])

    def test_missing_output_tokens_never_falls_back_to_kept_row_throughput(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mxfp4 = make_run(base / "mx", "mxfp4", missing_rollout_tokens=True)
            bf16 = make_run(base / "bf", "bf16bf16")
            report = compare_runs(mxfp4, bf16)
            self.assertFalse(report["speed"]["passed"])
            self.assertIsNone(report["speed"]["mxfp4"]["tokens_per_second"])
            self.assertFalse(report["overall_accepted"])

    def test_rejects_rollout_token_total_that_disagrees_with_raw_finished_requests(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mxfp4 = make_run(base / "mx", "mxfp4", wrong_rollout_tokens=True)
            bf16 = make_run(base / "bf", "bf16bf16")
            report = compare_runs(mxfp4, bf16)
            self.assertFalse(report["speed"]["passed"])
            self.assertTrue(any("raw output tokens disagree" in reason
                                for reason in report["speed"]["mxfp4"]["reasons"]))

    def test_rejects_nonexact_filter_group_generation_count(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mxfp4 = make_run(base / "mx", "mxfp4")
            bf16 = make_run(base / "bf", "bf16bf16")
            log_path = mxfp4 / "train.log"
            lines = log_path.read_text(encoding="utf-8").splitlines()
            removed = 0
            for index, line in enumerate(lines):
                if "callbacks: step=3" in line:
                    # Remove one of step 3's 32 completed responses.
                    del lines[index - 1]
                    removed = 1
                    break
            self.assertEqual(removed, 1)
            log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            report = compare_runs(mxfp4, bf16)
            self.assertFalse(report["raw_rollout_accounting"]["mxfp4"]["passed"])
            self.assertFalse(report["speed"]["passed"])

    def test_kl_failure_is_separate_from_lifecycle_graph_and_speed(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mxfp4 = make_run(base / "mx", "mxfp4", kl=0.002)
            bf16 = make_run(base / "bf", "bf16bf16")
            report = compare_runs(mxfp4, bf16)
            self.assertTrue(report["lifecycle"]["mxfp4"]["passed"])
            self.assertTrue(report["graph_proof"]["mxfp4"]["passed"])
            self.assertTrue(report["speed"]["passed"])
            self.assertFalse(report["sampled_token_kl"]["mxfp4"]["passed"])
            self.assertEqual(report["full_vocabulary_kl"]["status"], "not_measured")
            self.assertFalse(report["overall_accepted"])

    def test_source_identity_mismatch_blocks_comparison(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mxfp4 = make_run(base / "mx", "mxfp4")
            bf16 = make_run(base / "bf", "bf16bf16", source_digest="9" * 64)
            report = compare_runs(mxfp4, bf16)
            self.assertFalse(report["identity"]["passed"])
            self.assertFalse(report["overall_accepted"])

    def test_launcher_hash_mismatch_blocks_pair_even_when_each_arm_is_valid(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mxfp4 = make_run(base / "mx", "mxfp4")
            bf16 = make_run(base / "bf", "bf16bf16")
            receipt_path = next((bf16 / "gates").glob("*/owned-exit-receipt.json"))
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            receipt["launcher_sha256"] = "0" * 64
            receipt_path.write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")
            (receipt_path.parent / "launcher.sha256").write_text("0" * 64 + "\n", encoding="utf-8")
            report = compare_runs(mxfp4, bf16)
            self.assertTrue(report["lifecycle"]["bf16bf16"]["passed"])
            self.assertFalse(report["identity"]["passed"])
            self.assertTrue(any("terminal launcher_sha256 differs" in reason
                                for reason in report["identity"]["reasons"]))
            self.assertFalse(report["overall_accepted"])

    def test_rejects_raw_config_changed_after_source_manifest_was_written(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mxfp4 = make_run(base / "mx", "mxfp4")
            bf16 = make_run(base / "bf", "bf16bf16")
            with (mxfp4 / "train-config.yaml").open("a", encoding="utf-8") as stream:
                stream.write("# edited after validation\n")
            report = compare_runs(mxfp4, bf16)
            self.assertFalse(report["identity"]["passed"])
            self.assertTrue(any("raw train-config.yaml" in reason
                                for reason in report["identity"]["reasons"]))

    def test_rejects_bf16_manifest_claiming_native_only_overlay(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mxfp4 = make_run(base / "mx", "mxfp4")
            bf16 = make_run(base / "bf", "bf16bf16")
            terminal = json.loads(
                next((bf16 / "gates").glob("*/owned-exit-receipt.json")).read_text(encoding="utf-8")
            )
            native = "overlay/lumenrl/engine/inference/atom_patch/native_mxfp4_preflight.py"
            native_hash = _digest_file(bf16 / native)
            with (bf16 / "source-and-policy.sha256").open("a", encoding="utf-8") as stream:
                stream.write(f"{native_hash}  {terminal['run_root']}/{native}\n")
            report = compare_runs(mxfp4, bf16)
            self.assertFalse(report["identity"]["passed"])
            self.assertTrue(any("BF16 source manifest unexpectedly contains native-only" in reason
                                for reason in report["identity"]["reasons"]))


if __name__ == "__main__":
    unittest.main()
