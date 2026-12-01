"""CPU regression for the live B1/B2 effective-config semantic hash."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAIR_ROOT = ROOT / "work" / "native-precision-pair-v1"
EVIDENCE_ROOT = ROOT / "outputs" / "native-precision-pair-precision-20261130-v1"
sys.path.insert(0, str(PAIR_ROOT))
sys.path.insert(0, str(HERE))

import generation_driver as driver
import precision_pair_contract as pair_contract


def _historical_arm(arm: str) -> dict:
    path = EVIDENCE_ROOT / f"{arm}.json"
    return json.loads(path.read_text(encoding="utf-8"))


@unittest.skipUnless(
    (EVIDENCE_ROOT / "B1.json").is_file() and (EVIDENCE_ROOT / "B2.json").is_file(),
    "local historical B1/B2 effective-config evidence is not present",
)
class ServingConfigNormalizationTests(unittest.TestCase):
    def test_real_b1_b2_effective_configs_hash_to_one_semantic_recipe(self):
        b1 = _historical_arm("B1")
        b2 = _historical_arm("B2")
        config1 = driver._make_serving_config(
            b1["requested_engine_config"], b1["effective_config"], {},
            worker_inventory=b1["worker_inventory"],
        )
        config2 = driver._make_serving_config(
            b2["requested_engine_config"], b2["effective_config"], {},
            worker_inventory=b2["worker_inventory"],
        )

        self.assertNotEqual(
            b1["effective_config"]["port"], b2["effective_config"]["port"]
        )
        self.assertNotEqual(
            b1["effective_config"]["parallel_config"]["data_parallel_base_port"],
            b2["effective_config"]["parallel_config"]["data_parallel_base_port"],
        )
        self.assertNotEqual(
            b1["effective_config"]["quant_config"], b2["effective_config"]["quant_config"]
        )
        self.assertNotEqual(driver._serving_config_sha256(config1), driver._serving_config_sha256(config2))
        self.assertEqual(
            driver._serving_config_semantic_sha256(config1),
            driver._serving_config_semantic_sha256(config2),
        )
        self.assertEqual(config1["effective_engine_config"], config2["effective_engine_config"])
        self.assertEqual(
            config1["worker_inventory_semantics_sha256"],
            config2["worker_inventory_semantics_sha256"],
        )
        # Audit gets the unmodified raw receipts even though volatile values do
        # not participate in the A/B semantic recipe digest.
        self.assertEqual(config1["effective_engine_config_raw"], b1["effective_config"])
        self.assertEqual(config2["effective_engine_config_raw"], b2["effective_config"])

    def test_semantic_gate_rejects_tp_true_vocab_and_quant_exclusion_changes(self):
        effective = _historical_arm("B1")["effective_config"]
        bad_tp = copy.deepcopy(effective)
        bad_tp["tensor_parallel_size"] = 2
        with self.assertRaisesRegex(RuntimeError, "tensor_parallel_size"):
            driver._normalize_effective_engine_config(bad_tp)

        bad_vocab = copy.deepcopy(effective)
        bad_vocab["true_vocab_size"] = 151936
        with self.assertRaisesRegex(RuntimeError, "true-vocabulary"):
            driver._normalize_effective_engine_config(bad_vocab)

        bad_quant = copy.deepcopy(effective)
        bad_quant["online_quant_config"]["exclude_layer"] = []
        with self.assertRaisesRegex(RuntimeError, "excluding lm_head"):
            driver._normalize_effective_engine_config(bad_quant)

    def test_unlisted_parallel_semantics_remain_hash_visible(self):
        effective = _historical_arm("B1")["effective_config"]
        baseline = driver._normalize_effective_engine_config(effective)
        changed = copy.deepcopy(effective)
        changed["parallel_config"]["data_parallel_size"] = 2
        self.assertNotEqual(baseline, driver._normalize_effective_engine_config(changed))


if __name__ == "__main__":
    unittest.main()
