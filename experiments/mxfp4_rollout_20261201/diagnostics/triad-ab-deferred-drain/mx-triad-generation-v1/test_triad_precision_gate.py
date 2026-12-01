"""CPU contracts for triad's independent live inventory and SHM receipt gate."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

import triad_precision_gate as gate


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "outputs" / "native-precision-pair-precision-20261130-v1"


def _arm(arm: str) -> dict:
    return json.loads((EVIDENCE / f"{arm}.json").read_text(encoding="utf-8"))


@unittest.skipUnless(
    (EVIDENCE / "B1.json").is_file() and (EVIDENCE / "B2.json").is_file(),
    "local historical B1/B2 receipt evidence is not present",
)
class TriadPrecisionGateTests(unittest.TestCase):
    def test_accepts_historical_atom_inventory_and_public_shm_receipts(self):
        for arm in ("B1", "B2"):
            cell = _arm(arm)
            gate.validate_worker_receipts(
                cell["worker_inventory"], cell["weight_sync"], expected_arm=arm
            )

    def test_normalized_live_inventory_ignores_arm_and_diagnostic_versions(self):
        b1 = _arm("B1")["worker_inventory"]
        b2 = _arm("B2")["worker_inventory"]
        self.assertEqual(gate.worker_inventory_semantics(b1), gate.worker_inventory_semantics(b2))
        self.assertEqual(
            gate.worker_inventory_semantics_sha256(b1),
            gate.worker_inventory_semantics_sha256(b2),
        )

    def test_rejects_missing_target_or_quantized_lm_head(self):
        inventory = copy.deepcopy(_arm("B1")["worker_inventory"])
        inventory["modules"].pop()
        with self.assertRaisesRegex(RuntimeError, "all trusted targets|every trusted target"):
            gate.validate_worker_inventory(inventory, expected_arm="B1")

        inventory = copy.deepcopy(_arm("B1")["worker_inventory"])
        inventory["lm_head"]["mxfp4_2d"] = True
        with self.assertRaisesRegex(RuntimeError, "lm_head"):
            gate.validate_worker_inventory(inventory, expected_arm="B1")

    def test_rejects_wrong_packed_dtype_or_weight_scale_layout(self):
        inventory = copy.deepcopy(_arm("B1")["worker_inventory"])
        inventory["modules"][0]["weight_dtype"] = "torch.float16"
        with self.assertRaisesRegex(RuntimeError, "packed weight/scale layout"):
            gate.validate_worker_inventory(inventory, expected_arm="B1")

        inventory = copy.deepcopy(_arm("B1")["worker_inventory"])
        inventory["modules"][0]["scale_shape"] = [6144, 127]
        with self.assertRaisesRegex(RuntimeError, "packed weight/scale layout"):
            gate.validate_worker_inventory(inventory, expected_arm="B1")

    def test_requires_completed_public_shm_receipt(self):
        inventory = _arm("B1")["worker_inventory"]
        with self.assertRaisesRegex(RuntimeError, "completed public SHM"):
            gate.validate_worker_receipts(inventory, None, expected_arm="B1")


if __name__ == "__main__":
    unittest.main()
