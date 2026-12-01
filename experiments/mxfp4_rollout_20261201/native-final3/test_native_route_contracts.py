from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
PREFLIGHT_PATH = ROOT / "overlay/lumenrl/engine/inference/atom_patch/native_mxfp4_preflight.py"
spec = importlib.util.spec_from_file_location("native_mxfp4_preflight_contract", PREFLIGHT_PATH)
preflight = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(preflight)

RECEIPTS_PATH = ROOT / "rl2_validate_native_graph_receipts.py"
spec = importlib.util.spec_from_file_location("native_graph_receipt_contract", RECEIPTS_PATH)
receipts = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(receipts)
RUNNER = (ROOT / "run_native_mxfp4_final3_rack65.sh").read_text(encoding="utf-8")


class NativeRouteEnvironmentTests(unittest.TestCase):
    def test_valid_native_environment(self):
        env = {
            "LUMEN_ATOM_NATIVE_MXFP4_GRAPH": "1",
            "LUMEN_ATOM_RL_PATCH": "1",
            "LUMEN_ATOM_MXFP4_2D": "1",
            "LUMEN_ATOM_MAIN_LIFECYCLE": "1",
            "LUMEN_ATOM_CLEAN_MAIN_RECIPE": "0",
            "LUMENRL_ATOM_OP_ALIGNMENT": "0",
            "LUMEN_ATOM_MAIN_AITER_COMPAT": "0",
            "LUMEN_ATOM_ALIGNED_GRAPH": "0",
            "LUMEN_ATOM_ALIGNED_GRAPH_PAGED": "0",
            "ATOM_ALIGNED_KV_PACK": "0",
            "ATOM_FORCE_ATTN_TRITON": "0",
            "ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM": "1",
        }
        with patch.dict(os.environ, env, clear=True):
            preflight.validate_native_environment()

    def test_rejects_aligned_adapter_and_policy(self):
        env = {
            "LUMEN_ATOM_NATIVE_MXFP4_GRAPH": "1",
            "LUMEN_ATOM_RL_PATCH": "1",
            "LUMEN_ATOM_MXFP4_2D": "1",
            "LUMEN_ATOM_MAIN_LIFECYCLE": "1",
            "ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM": "1",
        }
        for name, value in (("LUMEN_ATOM_MAIN_AITER_COMPAT", "1"),
                            ("LUMENRL_ATOM_OP_ALIGNMENT", "1"),
                            ("LUMEN_ATOM_CLEAN_MAIN_RECIPE", "1")):
            with self.subTest(name=name), patch.dict(os.environ, {**env, name: value}, clear=True):
                with self.assertRaises(RuntimeError):
                    preflight.validate_native_environment()


class NativeGraphReceiptTests(unittest.TestCase):
    def _event(self, kind: str, replica: int, *, window=None) -> str:
        row = {"event": kind, "pid": 1000 + replica, "replica": str(replica), "rank": "0",
               "key": [64, 0], "phase": "decode", "segments": 2,
               "region_graph_sha256": receipts.PINNED_GRAPH_SHA256,
               "window": window, "replay_count": 2 if kind == "replay" else None}
        return "RL2_GRAPH_SUCCESS " + json.dumps(row, sort_keys=True)

    def test_bf16_requires_post_step_window_replay_not_warmup_only(self):
        lines = []
        for replica in range(8):
            lines.append(self._event("capture", replica))
            lines.append(self._event("replay", replica, window=None))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "arm.log"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                receipts.validate(path, native_mxfp4=False)

    def test_bf16_accepts_post_step_window_replay_all_ranks(self):
        lines = []
        for replica in range(8):
            lines.append(self._event("capture", replica))
            lines.append(self._event("replay", replica, window="post_step1"))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "arm.log"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            self.assertEqual(len(receipts.validate(path, native_mxfp4=False)["replicas"]), 8)

    def test_native_requires_startup_refit_and_post_refit_replay(self):
        lines = []
        rows = []
        for replica in range(8):
            pid = 1000 + replica
            row = {"rank": 0, "pid": pid, "mxfp4_2d_target_count": 144,
                   "refit_generation": 1, "refit_installed": True,
                   "replica_rank": replica, "c1_hit": 0, "c1_fallback": 0}
            rows.append(row)
            lines.append(f"NATIVE_MXFP4_STARTUP_RECEIPTS replica={replica} records={[row]}")
            lines.append(self._event("capture", replica))
        lines.append(f"native_mxfp4_weight_sync step=0 wire_version=1 per_rank={rows}")
        for replica in range(8):
            lines.append(self._event("replay", replica, window="post_step1"))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "arm.log"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            result = receipts.validate(path, native_mxfp4=True)
            self.assertEqual(result["post_refit"]["generation"], 1)
            self.assertEqual(len(result["replicas"]), 8)


class NativeRunnerContractTests(unittest.TestCase):
    def test_locked_runner_initializes_roots_before_native_overlay_checks(self):
        root_assignment = RUNNER.index("RUN_ROOT=$H/results/rl2-$TAG-rack65")
        overlay_check = RUNNER.index("[[ -s $RUN_ROOT/overlay/lumenrl/engine/inference/atom_patch/native_mxfp4_preflight.py")
        self.assertLess(root_assignment, overlay_check)
        lumen_assignment = RUNNER.index("LUMENRL=$D/$LUMENRL_NAME")
        self.assertLess(lumen_assignment, overlay_check)

    def test_runner_pins_verified_rack65_trainer_base(self):
        self.assertIn("a75c2d6aba7347a799b3f6068550c02570a84350b302ead1aa24e6166d2abd7e", RUNNER)
        self.assertNotIn("77413b3971994438f10da11b45ae724dcf1d755f0b59596c39164932c06d11f7", RUNNER)

    def test_outer_gate_can_name_and_track_owned_training_container(self):
        self.assertIn("NAME=${RL2_CONTAINER_NAME:-xdai-rl2-8gpu-$TAG}", RUNNER)
        self.assertIn("CIDFILE=${RL2_CONTAINER_CIDFILE:-}", RUNNER)
        self.assertIn('"${CIDFILE_ARGS[@]}"', RUNNER)

    def test_runner_rejects_partial_run_output_reuse(self):
        for artifact in ("source-and-policy.sha256", "gpu-status-before.txt", "gpu-status-after.txt",
                         "native-graph-window.txt", "native-graph-receipts.json", "flydsl-cache"):
            self.assertIn(artifact, RUNNER)


if __name__ == "__main__":
    unittest.main()
