from __future__ import annotations

import hashlib
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
WRAPPER = HERE / "rack65_native_final3_aggregate_pair_gate.sh"
BASE = HERE / "fixtures/archive/work/native-final3-aggregate-pair-v1" / WRAPPER.name
PUBLIC_HELPER = (HERE / "fixtures/archive/work/native-caller-fixed-workload-runner-v1"
                 / "kfd_preflight.py")
HELPER_SHA256 = "7b8f92416ed35519e59f402e2c2c2e94b12376d9b265ec07b14454d11b1fc82d"


class PublicKfdHelperContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = WRAPPER.read_text(encoding="utf-8") if WRAPPER.exists() else ""

    def test_wrapper_reuses_sha_pinned_public_helper_with_private_ipc_and_rw_tmp(self):
        self.assertIn("KFD_HELPER_SHA256=" + HELPER_SHA256, self.source)
        self.assertIn("native-caller-fixed-workload-reviewed-20261130-v1", self.source)
        self.assertIn("sha256sum --strict", self.source)
        self.assertIn("--ipc private", self.source)
        self.assertIn("--read-only", self.source)
        self.assertIn("--device=/dev/kfd", self.source)
        self.assertIn("${KFD_DEVICES[@]}", self.source)
        self.assertIn('HOME=/tmp', self.source)
        self.assertIn('TMPDIR=/tmp', self.source)
        self.assertIn('PYTHONFAULTHANDLER=1', self.source)
        self.assertIn('PYTHONUNBUFFERED=1', self.source)
        self.assertIn("--mount \"type=bind,src=$KFD_TMP,dst=/tmp\"", self.source)
        self.assertIn("docker start -a", self.source)
        self.assertIn("kfd_helper_sha256", self.source)

    def test_public_helper_source_matches_the_pinned_digest(self):
        self.assertEqual(hashlib.sha256(PUBLIC_HELPER.read_bytes()).hexdigest(), HELPER_SHA256)

    def test_training_command_and_arm_configuration_remain_from_pair_v1(self):
        self.assertTrue(BASE.is_file())
        self.assertEqual(hashlib.sha256(BASE.read_bytes()).hexdigest(),
                         "9013d6d5aed4b987a8954e7d1be18985b68f85ef8f305c7cfe5f789d3a5d2e73")
        baseline = BASE.read_text(encoding="utf-8")
        self.assertIn('export RL2_STEPS=3 RL2_FINAL=1 RL2_ALIGNED_GRAPH=0 RL2_C1=0 RL2_GRAPH_MAX=64', self.source)
        self.assertIn('export RL2_FINAL_NATIVE_MXFP4_GRAPH=1 RL2_EXCLUDE_LAYER=lm_head', self.source)
        self.assertIn('export RL2_FINAL_NATIVE_MXFP4_GRAPH=0', self.source)
        training_line = 'timeout --signal=TERM --kill-after=60s 45000s bash "$RUN_ROOT/run_native_mxfp4_final3_rack65.sh" --locked "$TAG"'
        self.assertEqual(self.source.count(training_line), 1)
        self.assertEqual(baseline.count(training_line), 1)

    def test_acceptance_binds_helper_hash_and_wrapper_keeps_no_process_enumeration(self):
        acceptance = (HERE / "acceptance.py").read_text(encoding="utf-8")
        self.assertIn("kfd_helper_sha256", acceptance)
        self.assertIn(HELPER_SHA256, acceptance)
        self.assertNotRegex(self.source, r"\bamd-smi\s+process\b")
        self.assertNotRegex(self.source, r"\bdocker\s+ps\b")
        self.assertIn("docker inspect --format '{{.Name}} {{.Image}}' \"$cid\"", self.source)
        self.assertIn('docker rm -f "$cid"', self.source)


if __name__ == "__main__":
    unittest.main()
