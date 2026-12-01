from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent / "fixtures/archive"
PAIR_ACCEPTANCE = Path(__file__).resolve().parent / "acceptance.py"
WRAPPER = Path(__file__).resolve().parent / "rack65_native_final3_aggregate_pair_gate.sh"
FROZEN_WRAPPER = ROOT / "work" / "native-final3-launch-v1" / "rack65_native_final3_gate.sh"
PRIOR_AGGREGATE_WRAPPER = (ROOT / "work" / "native-final3-aggregate-launch-v2"
                          / "rack65_native_final3_aggregate_gate.sh")
FROZEN_ACCEPTANCE = ROOT / "work" / "native_final3_acceptance" / "acceptance.py"


def _sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_acceptance(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sample(phase: str, index: int, *, missing_gpu: int | None = None,
            busy_gpu: int | None = None, state_rc: int = 0, clock_rc: int = 0,
            empty_clock: bool = False) -> dict:
    devices = [
        {"gpu": gpu, "utilization_pct": int(gpu == busy_gpu),
         "vram_used_bytes": 128_000_000}
        for gpu in range(8) if gpu != missing_gpu
    ]
    return {
        "schema": "rl2-aggregate-gpu-idle/v1",
        "phase": phase,
        "sample": index,
        "status": "pass" if state_rc == 0 and clock_rc == 0 and busy_gpu is None and missing_gpu is None else "fail",
        "idle_gate_mode": "aggregate_only",
        "shared_process_inspection_performed": False,
        "devices": devices,
        "command_exit_codes": {"rocm_smi_state": state_rc, "rocm_smi_clocks": clock_rc},
        "clock_snapshot": "" if empty_clock else "GPU clocks snapshot\nGPU[0] sclk: 1000 MHz",
        "timestamp_utc": "2026-11-30T00:00:00Z",
    }


def _write_gate(gate: Path, mutate=None) -> None:
    for phase in ("before-kfd", "before-workload", "after-workload"):
        rows = [_sample(phase, sample) for sample in (1, 2, 3)]
        if mutate is not None:
            rows = mutate(phase, rows)
        (gate / f"gpu-idle-{phase}.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


class AggregateIdleAcceptanceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.acceptance = _load_acceptance(PAIR_ACCEPTANCE, "aggregate_pair_acceptance")

    def test_accepts_explicit_aggregate_only_schema_without_process_enumeration(self):
        with tempfile.TemporaryDirectory() as temporary:
            gate = Path(temporary)
            _write_gate(gate)
            problems = [problem for phase in ("before-kfd", "before-workload", "after-workload")
                        for problem in self.acceptance._check_idle_gate(gate, phase)]
        self.assertEqual(problems, [])

    def test_rejects_empty_missing_gpu_busy_gpu_failed_query_and_empty_clocks(self):
        cases = {
            "empty": lambda phase, rows: [],
            "missing_gpu": lambda phase, rows: [_sample(phase, i, missing_gpu=7) if i == 2 else row
                                                 for i, row in enumerate(rows, 1)],
            "busy_gpu": lambda phase, rows: [_sample(phase, i, busy_gpu=4) if i == 1 else row
                                              for i, row in enumerate(rows, 1)],
            "failed_query": lambda phase, rows: [_sample(phase, i, state_rc=9) if i == 3 else row
                                                  for i, row in enumerate(rows, 1)],
            "empty_clock_snapshot": lambda phase, rows: [
                _sample(phase, i, empty_clock=True) if i == 1 else row
                for i, row in enumerate(rows, 1)],
        }
        for label, mutate in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temporary:
                gate = Path(temporary)
                _write_gate(gate, mutate)
                problems = self.acceptance._check_idle_gate(gate, "before-workload")
                self.assertTrue(problems)

    def _run_wrapper_idle_parser(self, *, device_count=8, busy_gpu=None,
                                 state_rc=0, clock_rc=0, empty_clocks=False, duplicate_gpu=False):
        match = re.search(
            r'python3 - "\$GATE" "\$output" "\$sample" "\$phase" "\$state_rc" "\$clock_rc" '
            r"<<'PY' \|\| gate_rc=\$\?\n(?P<body>.*?)\nPY",
            WRAPPER.read_text(encoding="utf-8"), flags=re.DOTALL,
        )
        self.assertIsNotNone(match, "could not locate the production wrapper's aggregate idle parser")
        lines = []
        for gpu in range(device_count):
            util = 1 if gpu == busy_gpu else 0
            lines.extend((f"GPU[{gpu}] : GPU use (%): {util}",
                          f"GPU[{gpu}] : VRAM Total Used Memory (B): 100000000"))
        if duplicate_gpu:
            lines.extend(("GPU[0] : GPU use (%): 0",
                          "GPU[0] : VRAM Total Used Memory (B): 100000000"))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "idle.jsonl"
            (root / ".gpu-state.tmp").write_text("\n".join(lines) + "\n", encoding="utf-8")
            clocks = "" if empty_clocks else "GPU clocks snapshot\n"
            (root / ".gpu-clocks.tmp").write_text(clocks, encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-c", match.group("body"), str(root), str(output),
                 "1", "before-workload", str(state_rc), str(clock_rc)],
                check=False, capture_output=True, text=True,
            )
            row = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
            return result, row

    def test_production_idle_parser_passes_aggregate_sample_without_process_enumeration(self):
        result, row = self._run_wrapper_idle_parser()
        self.assertEqual(result.returncode, 0)
        self.assertEqual(row["schema"], self.acceptance.IDLE_GATE_SCHEMA)
        self.assertEqual(row["status"], "pass")
        self.assertEqual(len(row["devices"]), 8)
        self.assertFalse(row["shared_process_inspection_performed"])

    def test_production_idle_parser_rejects_empty_missing_busy_and_failed_queries(self):
        cases = (
            {"device_count": 0}, {"device_count": 7}, {"busy_gpu": 5},
            {"duplicate_gpu": True}, {"state_rc": 7}, {"clock_rc": 9}, {"empty_clocks": True},
        )
        for arguments in cases:
            with self.subTest(arguments=arguments):
                result, row = self._run_wrapper_idle_parser(**arguments)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(row["status"], "fail")


class SharedWrapperContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = WRAPPER.read_text(encoding="utf-8") if WRAPPER.exists() else ""

    def test_wrapper_supports_both_arms_with_same_hash_bound_source(self):
        self.assertIn("usage: wrapper ARM TAG RUN_ROOT", self.source)
        self.assertIn("ARM=$1", self.source)
        self.assertIn("ARM == mxfp4 || $ARM == bf16bf16", self.source)
        self.assertIn('LAUNCHER_SHA256=$(sha256sum "${BASH_SOURCE[0]}"', self.source)
        self.assertIn('export RL2_PRECISION="$ARM"', self.source)
        self.assertIn('export RL2_FINAL_NATIVE_MXFP4_GRAPH=1 RL2_EXCLUDE_LAYER=lm_head', self.source)
        self.assertIn("unset RL2_EXCLUDE_LAYER", self.source)

    def test_frozen_historical_sources_and_prior_diagnostic_remain_unchanged(self):
        self.assertEqual(_sha256(FROZEN_WRAPPER),
                         "79ca49577cbbbf4fb139e03bf0e440b58348786e7431a369038c1ee98d0a01fd")
        self.assertEqual(_sha256(PRIOR_AGGREGATE_WRAPPER),
                         "abf367e3d8fb737aad1cbc73035fbf3eb29135d62b793d59051bdc0379799cbf")
        self.assertEqual(_sha256(FROZEN_ACCEPTANCE),
                         "1d2bb164e48e97283addbb99b15168f439c9dc2b015dd118bf356133e0d687fc")

    def test_one_launcher_captures_arm_specific_canonical_graph_and_head_settings(self):
        self.assertEqual(self.source.count("LAUNCHER_SHA256=$(sha256sum"), 1)
        self.assertLess(self.source.index("LAUNCHER_SHA256=$(sha256sum"),
                        self.source.index("if [[ $ARM == mxfp4 ]]"))
        self.assertIn('export RL2_FINAL_NATIVE_MXFP4_GRAPH=1 RL2_EXCLUDE_LAYER=lm_head', self.source)
        self.assertIn('export RL2_FINAL_NATIVE_MXFP4_GRAPH=0', self.source)
        self.assertIn('RL2_STEPS=3 RL2_FINAL=1 RL2_ALIGNED_GRAPH=0 RL2_C1=0 RL2_GRAPH_MAX=64',
                      self.source)
        self.assertNotRegex(self.source, r"\bamd-smi\s+process\b")
        self.assertNotIn("process_reports_no_running", self.source)
        self.assertIn("docker inspect --format '{{.Name}} {{.Image}}' \"$cid\"", self.source)


if __name__ == "__main__":
    unittest.main()
