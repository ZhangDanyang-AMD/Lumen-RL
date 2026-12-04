"""Sampling decisions must happen before CUDA metadata is copied to the host."""

from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


def _load(tmp_path):
    path = (
        Path(__file__).resolve().parents[3]
        / "lumenrl"
        / "engine"
        / "inference"
        / "atom_patch"
        / "decode_profile.py"
    )
    spec = importlib.util.spec_from_file_location("decode_profile_lazy_metadata_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class LazyMetadataSamplingTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ)
        self.env.start()
        for name in (
        "ATOM_DECODE_PROFILE",
        "ATOM_DECODE_PROFILE_DIR",
        "ATOM_DECODE_PROFILE_PATH",
        "ATOM_DECODE_PROFILE_MODE",
        "ATOM_DECODE_PROFILE_EVERY",
        "ATOM_DECODE_PROFILE_MAX_STEPS",
        "ATOM_DECODE_PROFILE_SKIP_FIRST",
        ):
            os.environ.pop(name, None)
        os.environ.update(
            {
                "ATOM_DECODE_PROFILE": "1",
                "ATOM_DECODE_PROFILE_DIR": self.tmp_dir.name,
                "ATOM_DECODE_PROFILE_MODE": "decode",
                "ATOM_DECODE_PROFILE_SKIP_FIRST": "2",
                "ATOM_DECODE_PROFILE_EVERY": "2",
                "ATOM_DECODE_PROFILE_MAX_STEPS": "10",
            }
        )
        self.profile = _load(self.tmp_dir.name)

    def tearDown(self):
        self.env.stop()
        self.tmp_dir.cleanup()

    def test_unsampled_forwards_do_not_collect_device_metadata(self):
        metadata_reads = []
        sampled_steps = []

        def read_metadata():
            metadata_reads.append(True)
            return {"context_lens": [4, 8]}

        for _ in range(6):
            step = self.profile.begin_step("decode", meta_factory=read_metadata)
            if step is not None:
                sampled_steps.append(step.step)
            self.profile.end_step(step)

        self.assertEqual(sampled_steps, [4, 6])
        self.assertEqual(len(metadata_reads), len(sampled_steps))

    def test_filtered_forwards_do_not_collect_device_metadata(self):
        metadata_reads = []

        def read_metadata():
            metadata_reads.append(True)
            return {"context_lens": [4, 8]}

        step = self.profile.begin_step("prefill", meta_factory=read_metadata)

        self.assertIsNone(step)
        self.assertEqual(metadata_reads, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
