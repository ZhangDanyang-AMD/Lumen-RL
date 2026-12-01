import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch


SCRIPT = Path(__file__).with_name("recover_checkpoint_v1.py")
SPEC = importlib.util.spec_from_file_location("recover_checkpoint_v1", SCRIPT)
recovery = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(recovery)


class RecoveryEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.root = self.base / recovery.RUN_ROOT_NAME_EXPECTED
        self.root.mkdir()
        self.old_run_root = recovery.RUN_ROOT_EXPECTED
        self.old_failure_path = recovery.RUN_ROOT_FROM_DIAGNOSTIC
        self.old_reference_root = recovery.v11.RUN_ROOT_EXPECTED
        recovery.RUN_ROOT_EXPECTED = str(self.root)
        recovery.RUN_ROOT_FROM_DIAGNOSTIC = f"{self.root}/diag/latest/rank-00/latest_update.pt"
        recovery.v11.RUN_ROOT_EXPECTED = str(self.root)
        self.diagnostic_path = self.base / "diagnostic.json"
        self.observation_path = self.base / "observation.json"
        self.diagnostic = self._diagnostic()
        self.observation = self._observation()
        self._write_evidence()
        self.hash_patches = (
            patch.object(recovery, "DIAGNOSTIC_SHA256", recovery.sha256_file(self.diagnostic_path)),
            patch.object(recovery, "OBSERVATION_SHA256", recovery.sha256_file(self.observation_path)),
        )
        for item in self.hash_patches:
            item.start()

    def tearDown(self):
        for item in self.hash_patches:
            item.stop()
        recovery.RUN_ROOT_EXPECTED = self.old_run_root
        recovery.RUN_ROOT_FROM_DIAGNOSTIC = self.old_failure_path
        recovery.v11.RUN_ROOT_EXPECTED = self.old_reference_root
        self.temp.cleanup()

    @staticmethod
    def _diagnostic():
        target = f"{recovery.RUN_ROOT_EXPECTED}/diag/latest/rank-00/latest_update.pt"
        stdout = (
            "Traceback (most recent call last):\n"
            "  File \"/stage/smci_v10_snapshot_inventory.py\", line 123, in inventory_run\n"
            "    if not snapshot.is_file():\n"
            f"PermissionError: [Errno 13] Permission denied: '{target}'\n"
        )
        return {
            "snapshot-inventory.stdout": stdout,
            "snapshot-inventory.json": None,
            "rl2-summary.json": None,
            "run-status.json": json.dumps({
                "exit_code": 10,
                "snapshot_inventory_exit": 1,
                "run_id": recovery.RUN_ID_EXPECTED,
                "image": recovery.IMAGE_ID_EXPECTED,
                "end_utc": "2026-12-01T06:36:21Z",
                "snapshot_inventory": "snapshot-inventory.json",
            }),
            "wrapper-exit.json": json.dumps({
                "exit_code": 10, "cleanup_checked": True, "numa_changed": False,
            }),
            "completion_lines": [
                f"Saved checkpoint to {recovery.RUN_ROOT_EXPECTED}/ckpt/global_step_50/checkpoint_50.pt (step=50)",
                f"Saved Ray checkpoint to {recovery.RUN_ROOT_EXPECTED}/ckpt/global_step_50 (global_step=50)",
            ],
            "checkpoint_inventory": [
                {"path": relative, "size": 1, "mode": "0o644"}
                for relative in sorted(recovery.EXPECTED_CHECKPOINT_PATHS)
            ],
        }

    def _observation(self):
        gate_names = (
            "gpu-idle-before.json", "gpu-idle-after-exit.json",
            "gpu-idle-before-training.json", "gpu-idle-after-kfd.json",
            "gpu-idle-after-training-settled.json",
        )
        return {
            "utc": "2026-12-01T06:40:54.338678+00:00",
            "run_root": recovery.RUN_ROOT_EXPECTED,
            "run_root_exists": True,
            "owned_wrapper_live": False,
            "run-status.json": {
                "exit_code": 10, "snapshot_inventory_exit": 1,
                "run_id": recovery.RUN_ID_EXPECTED, "image": recovery.IMAGE_ID_EXPECTED,
            },
            "wrapper-exit.json": {
                "exit_code": 10, "cleanup_checked": True, "numa_changed": False,
            },
            "idle_gates": {
                name: {"status": "pass", "sample_count": 3, "world_size": 8}
                for name in gate_names
            },
            "completed_steps_in_log_window": 50,
            "log_window_complete": True,
            "latest_actor_phases": {
                str(rank): {"rank": rank, "phase": "update_done", "sequence": 50}
                for rank in range(8)
            },
            "error_marker_counts": {
                "Traceback (most recent call last)": 0,
                "HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION": 0,
                "FINAL50_DOCKER_EXIT": 0,
                "RuntimeError:": 0,
            },
            "checkpoint_children": ["latest_checkpointed_iteration.txt", "global_step_50"],
        }

    def _write_evidence(self):
        self.diagnostic_path.write_text(json.dumps(self.diagnostic), encoding="utf-8")
        self.observation_path.write_text(json.dumps(self.observation), encoding="utf-8")
        (self.root / "run-status.json").write_text(self.diagnostic["run-status.json"], encoding="utf-8")
        (self.root / "wrapper-exit.json").write_text(self.diagnostic["wrapper-exit.json"], encoding="utf-8")

    def _set_evidence(self):
        self._write_evidence()
        recovery.DIAGNOSTIC_SHA256 = recovery.sha256_file(self.diagnostic_path)
        recovery.OBSERVATION_SHA256 = recovery.sha256_file(self.observation_path)

    def test_allows_only_the_pinned_inventory_permission_failure(self):
        evidence = recovery.validate_failure_evidence(
            self.root, self.diagnostic_path, self.observation_path,
        )
        self.assertEqual(evidence["recovery_reason"], "snapshot_inventory_rank00_permission_denied")
        self.assertEqual(evidence["runner_final_exit_code"], 10)

    def test_other_inventory_failure_path_is_rejected(self):
        self.diagnostic["snapshot-inventory.stdout"] = self.diagnostic["snapshot-inventory.stdout"].replace(
            "rank-00/latest_update.pt", "rank-01/latest_update.pt",
        )
        self._set_evidence()
        with self.assertRaisesRegex(ValueError, "does not match the exact rank-00 permission failure"):
            recovery.validate_failure_evidence(self.root, self.diagnostic_path, self.observation_path)

    def test_non_ten_run_exit_is_rejected(self):
        status = json.loads(self.diagnostic["run-status.json"])
        status["exit_code"] = 0
        self.diagnostic["run-status.json"] = json.dumps(status)
        self.observation["run-status.json"]["exit_code"] = 0
        self._set_evidence()
        with self.assertRaisesRegex(ValueError, "pinned exit-10 case"):
            recovery.validate_failure_evidence(self.root, self.diagnostic_path, self.observation_path)

    def test_cleanup_or_numa_failure_is_rejected(self):
        wrapper = json.loads(self.diagnostic["wrapper-exit.json"])
        wrapper["cleanup_checked"] = False
        self.diagnostic["wrapper-exit.json"] = json.dumps(wrapper)
        self.observation["wrapper-exit.json"]["cleanup_checked"] = False
        self._set_evidence()
        with self.assertRaisesRegex(ValueError, "cleanup and NUMA"):
            recovery.validate_failure_evidence(self.root, self.diagnostic_path, self.observation_path)

    def test_missing_post_exit_idle_pass_is_rejected(self):
        self.observation["idle_gates"]["gpu-idle-after-exit.json"]["status"] = "fail"
        self._set_evidence()
        with self.assertRaisesRegex(ValueError, "post-exit idle gate"):
            recovery.validate_failure_evidence(self.root, self.diagnostic_path, self.observation_path)

    def test_incomplete_rank_updates_are_rejected(self):
        self.observation["latest_actor_phases"]["7"]["sequence"] = 49
        self._set_evidence()
        with self.assertRaisesRegex(ValueError, "eight actors at update 50"):
            recovery.validate_failure_evidence(self.root, self.diagnostic_path, self.observation_path)

    def test_changed_pinned_evidence_bytes_are_rejected(self):
        self.observation_path.write_text(self.observation_path.read_text() + " ", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "observation SHA-256"):
            recovery.validate_failure_evidence(self.root, self.diagnostic_path, self.observation_path)


class RebuiltEvidenceTests(unittest.TestCase):
    def test_staged_real_summary_and_container_receipts_satisfy_pinned_cpu_contract(self):
        evidence = Path(__file__).with_name("evidence")
        summary = recovery.v11._read_json(evidence / "rl2-summary.rebuilt.json", "bundled summary")
        summary_result = recovery._validate_rebuilt_summary(summary)
        self.assertEqual(summary_result["step_count"], 50)
        self.assertFalse(summary_result["kl_qualification"])
        for kind in ("inventory", "summary"):
            receipt = recovery._read_json(evidence / f"{kind}-receipt.json", f"bundled {kind} receipt")
            container = recovery._validate_cpu_recovery_container(
                evidence / f"{kind}-inspect.json", receipt, kind=kind,
            )
            self.assertEqual(container["host_receipt_exit_code"], 0)
            self.assertTrue(container["source_and_run_mounts_read_only"])
            self.assertEqual(container["gpu_visibility"]["CUDA_VISIBLE_DEVICES"], "-1")

    def test_rebuilt_summary_retains_false_kl_qualification_but_passes_run_shape(self):
        summary = {
            "status": "RL_SHORT_RUN_VALID",
            "requested_steps": 50,
            "steps": [{"step": step, "kl_within_limit": step != 4} for step in range(1, 51)],
            "markers": {"tracebacks": 0, "aligned_graph_errors": 0},
            "all_steps_kl_within_limit": False,
            "kl_abs_limit": 0.001,
            "validations": [{"trainer_step": step, "callback_step": step} for step in (10, 20, 30, 40, 50)],
        }
        result = recovery._validate_rebuilt_summary(summary)
        self.assertEqual(result["step_count"], 50)
        self.assertFalse(result["all_steps_kl_within_limit"])
        self.assertFalse(result["kl_qualification"])

    def test_rebuilt_summary_missing_callback_is_rejected(self):
        summary = {
            "status": "RL_SHORT_RUN_VALID", "requested_steps": 50,
            "steps": [{"step": step, "kl_within_limit": step != 4} for step in range(1, 50)],
            "markers": {"tracebacks": 0, "aligned_graph_errors": 0},
            "all_steps_kl_within_limit": False, "kl_abs_limit": 0.001,
            "validations": [{"trainer_step": step, "callback_step": step} for step in (10, 20, 30, 40, 50)],
        }
        with self.assertRaisesRegex(ValueError, "exactly one ordered callback"):
            recovery._validate_rebuilt_summary(summary)

    def test_root_inventory_stdout_must_attest_all_rank50_snapshots(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "inventory.log"
            path.write_text(json.dumps({
                "status": "pass", "rank_snapshot_count": 8,
                "latest_sequence_by_rank": [50] * 8, "errors": [],
                "output": "/out/snapshot-inventory.root.json",
            }), encoding="utf-8")
            receipt = recovery._validate_inventory_stdout(path)
            self.assertEqual(receipt["rank_snapshot_count"], 8)
            path.write_text(json.dumps({
                "status": "pass", "rank_snapshot_count": 8,
                "latest_sequence_by_rank": [50] * 7 + [49], "errors": [],
                "output": "/out/snapshot-inventory.root.json",
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "eight step-50 snapshots"):
                recovery._validate_inventory_stdout(path)

    def test_full_inventory_json_requires_hashes_for_all_eight_secure_snapshots(self):
        rows = [{
            "rank": rank,
            "path": f"diag/latest/rank-{rank:02d}/latest_update.pt",
            "size_bytes": 1024,
            "sha256": f"{rank:064x}",
            "file_mode_octal": "0o600",
            "directory_mode_octal": "0o700",
            "latest_sequence": 50,
            "latest_event_size_bytes": 1024,
            "event_count": 50,
        } for rank in range(8)]
        value = {
            "status": "pass", "world_size": 8, "errors": [],
            "payload_policy": "opaque SHA-256 only; no torch.load or tensor/token value decoding",
            "run_root": recovery.RUN_ROOT_EXPECTED,
            "snapshot_root": f"{recovery.RUN_ROOT_EXPECTED}/diag/latest",
            "training_log": f"{recovery.RUN_ROOT_EXPECTED}/train.log",
            "latest_sequence_by_rank": [50] * 8,
            "orphan_temporary_files": [],
            "rank_snapshots": rows,
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "snapshot-inventory.root.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            result = recovery._validate_full_inventory_json(path)
            self.assertEqual(result["world_size"], 8)
            value["rank_snapshots"].pop()
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly eight rank rows"):
                recovery._validate_full_inventory_json(path)


class RecoveryCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.root = self.base / recovery.RUN_ROOT_NAME_EXPECTED
        self.root.mkdir()
        self.old_run_root = recovery.RUN_ROOT_EXPECTED
        self.old_reference_root = recovery.v11.RUN_ROOT_EXPECTED
        recovery.RUN_ROOT_EXPECTED = str(self.root)
        recovery.v11.RUN_ROOT_EXPECTED = str(self.root)
        self.evidence = {
            "runner_final_exit_code": 10,
            "snapshot_inventory_exit": 1,
            "diagnostic_sha256": "a" * 64,
            "observation_sha256": "b" * 64,
            "run_status_sha256": "c" * 64,
            "wrapper_exit_sha256": "d" * 64,
            "recovery_reason": "snapshot_inventory_rank00_permission_denied",
            "reconstructed_run": {
                "inventory": {"status": "pass"},
                "summary": {
                    "status": "RL_SHORT_RUN_VALID",
                    "all_steps_kl_within_limit": False,
                    "kl_abs_limit": 0.001,
                    "kl_qualification_reason": "reconstructed summary KL gate is false",
                },
                "training_contract": {"preflight_sha256": "e" * 64},
            },
        }
        self.manifest = []
        self._write_checkpoint()
        self.evidence["checkpoint_inventory"] = self.manifest

    def tearDown(self):
        recovery.RUN_ROOT_EXPECTED = self.old_run_root
        recovery.v11.RUN_ROOT_EXPECTED = self.old_reference_root
        self.temp.cleanup()

    def _zip(self, path, member):
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(member, "{}")

    def _write_checkpoint(self):
        ckpt = self.root / "ckpt"
        step = ckpt / "global_step_50"
        actor = step / "actor"
        actor.mkdir(parents=True)
        latest = ckpt / "latest_checkpointed_iteration.txt"
        latest.write_text("50\n", encoding="utf-8")
        for rank in range(8):
            for kind in ("model", "optim", "extra_state"):
                name = f"{kind}_world_size_8_rank_{rank}.pt"
                path = actor / name
                self._zip(path, f"{name}.json")
                self.manifest.append({"path": f"actor/{name}", "size": path.stat().st_size, "mode": "0o644"})
        controller = step / "checkpoint_50.pt"
        self._zip(controller, "controller.json")
        self.manifest.insert(0, {
            "path": "checkpoint_50.pt", "size": controller.stat().st_size, "mode": "0o644",
        })

    @staticmethod
    def _loader(path):
        if path.name.startswith("model_"):
            return {"weight": [1]}
        if path.name.startswith("optim_"):
            return {"state": {0: {"step": 50}}, "param_groups": [{"params": [0]}]}
        if path.name.startswith("extra_state_"):
            return {
                "global_step": 50, "lr_scheduler": {"last_epoch": 50},
                "rng": {"cpu": [1], "cuda": [2], "python": [3]},
            }
        return {
            "step": 50,
            "state_dict": {
                "step": 50, "format": "verl_ray_sharded", "metrics": {}, "algo": "ppo",
                "controller_state": {"version": 1, "prompt_cursor": 50},
            },
        }

    def test_checkpoint_report_preserves_nonzero_runner_outcome(self):
        output = self.base / "recovery-report.json"
        report = recovery.verify_checkpoint(
            self.root, output, evidence=self.evidence, checkpoint_loader=self._loader,
        )
        self.assertEqual(report["status"], "checkpoint_independently_verified")
        self.assertEqual(report["training_outcome"]["runner_final_exit_code"], 10)
        self.assertFalse(report["training_outcome"]["runner_final_exit_code_0_observed"])
        self.assertEqual(report["checkpoint"]["global_step"], 50)
        self.assertEqual(report["actor_shards"]["rank_count"], 8)
        self.assertEqual(report["file_manifest_coverage"]["checkpoint_files_hashed"], 26)
        self.assertFalse(report["kl_qualification"]["qualified"])
        self.assertFalse(report["kl_qualification"]["all_steps_kl_within_limit"])
        self.assertTrue(report["kl_qualification"]["checkpoint_content_result_independent_of_kl"])
        self.assertTrue(output.is_file())
        self.assertFalse((self.root / recovery.REPORT_NAME).exists())

    def test_changed_checkpoint_inventory_file_fails_closed(self):
        self.evidence["checkpoint_inventory"][0]["size"] += 1
        with self.assertRaisesRegex(ValueError, "checkpoint inventory differs"):
            recovery.verify_checkpoint(
                self.root, self.base / "report.json", evidence=self.evidence,
                checkpoint_loader=self._loader, write_report=False,
            )

    def test_report_cannot_be_written_inside_read_only_source(self):
        with self.assertRaisesRegex(ValueError, "outside the read-only run root"):
            recovery.verify_checkpoint(
                self.root, self.root / "recovery-report.json", evidence=self.evidence,
                checkpoint_loader=self._loader, write_report=False,
            )


if __name__ == "__main__":
    unittest.main()
