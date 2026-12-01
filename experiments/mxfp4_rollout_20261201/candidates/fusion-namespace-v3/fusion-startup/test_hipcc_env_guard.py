"""CPU-only regression checks for the scoped hipcc environment guard."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import unittest

from hipcc_env_guard import install


class HipccEnvironmentGuardTests(unittest.TestCase):
    def setUp(self):
        self.original = subprocess.check_output
        self.parent_env = os.environ.copy()
        self.addCleanup(self._restore)
        self.seen = []

        def fake_check_output(*args, **kwargs):
            self.seen.append((args, kwargs))
            return b"ok"

        subprocess.check_output = fake_check_output
        install()

    def _restore(self):
        subprocess.check_output = self.original
        os.environ.clear()
        os.environ.update(self.parent_env)

    def test_direct_hipcc_gets_copy_without_run_mode(self):
        os.environ["M64_FUSION_RUN_MODE"] = "verify"
        os.environ["KEEP_PARENT_SETTING"] = "parent"
        subprocess.check_output(["/opt/rocm/bin/hipcc", "--version"])
        args, kwargs = self.seen[-1]
        self.assertEqual(args[0][0], "/opt/rocm/bin/hipcc")
        self.assertNotIn("M64_FUSION_RUN_MODE", kwargs["env"])
        self.assertEqual(kwargs["env"]["KEEP_PARENT_SETTING"], "parent")
        self.assertEqual(os.environ["M64_FUSION_RUN_MODE"], "verify")

    def test_explicit_child_environment_is_preserved_except_run_mode(self):
        child = {"M64_FUSION_RUN_MODE": "fusion", "CUSTOM": "child"}
        subprocess.check_output([Path("/opt/rocm/bin/hipcc"), "--version"], env=child)
        self.assertEqual(child, {"M64_FUSION_RUN_MODE": "fusion", "CUSTOM": "child"})
        self.assertEqual(self.seen[-1][1]["env"], {"CUSTOM": "child"})

    def test_non_hipcc_subprocess_is_unchanged(self):
        os.environ["M64_FUSION_RUN_MODE"] = "verify"
        subprocess.check_output(["python", "-c", "pass"])
        self.assertNotIn("env", self.seen[-1][1])

    def test_other_compiler_named_executable_is_unchanged(self):
        os.environ["M64_FUSION_RUN_MODE"] = "verify"
        subprocess.check_output(["hipcc-wrapper", "--version"])
        self.assertNotIn("env", self.seen[-1][1])


if __name__ == "__main__":
    unittest.main()
