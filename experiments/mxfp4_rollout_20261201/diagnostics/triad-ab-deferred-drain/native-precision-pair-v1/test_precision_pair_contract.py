import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import precision_pair_contract as contract


def sample_cell(arm="A1"):
    precision = contract.arm_precision(arm)
    contexts = []
    replay_phases = {}
    for context in contract.CONTEXT_LENGTHS:
        prompt_hashes_by_request = []
        prompt_tokens_by_request = []
        requests = []
        for index in range(contract.WARMUP_COUNT + contract.TIMED_REQUEST_COUNT):
            prompt_hashes = [f"{context * 1000 + index * 100 + i + 1:064x}" for i in range(contract.BATCH_SIZE)]
            output_hashes = [f"{i + 100:064x}" for i in range(contract.BATCH_SIZE)]
            prompt_hashes_by_request.append(prompt_hashes)
            prompt_tokens_by_request.append([context] * contract.BATCH_SIZE)
            role = "warmup" if index == 0 else "timed"
            replay_phases[f"context{context}_{role}_{index}"] = 1
            requests.append({
                "role": role,
                "wall_ms": 100.0 + index,
                "started_unix_ns": 1000 + index * 10,
                "finished_unix_ns": 1005 + index * 10,
                "prompt_sha256": prompt_hashes,
                "output_token_count": [contract.OUTPUT_TOKENS] * contract.BATCH_SIZE,
                "output_sha256": output_hashes,
            })
        contexts.append({
            "context_tokens": context,
            "prompt_tokens_by_request": prompt_tokens_by_request,
            "prompt_sha256_by_request": prompt_hashes_by_request,
            "requests": requests,
        })
    target_names = contract.expected_target_names()
    quantized = precision == "mxfp4"
    inventory_modules = [
        {
            "name": name,
            "weight_dtype": "torch.uint8" if quantized else "torch.bfloat16",
            "mxfp4_2d": quantized,
            "weight_packed": quantized,
            "weight_storage_bytes": 1024,
            "scale_storage_bytes": 128 if quantized else 0,
        }
        for name in target_names
    ]
    return {
        "schema": contract.CELL_SCHEMA,
        "status": "complete",
        "arm": arm,
        "precision": precision,
        "cleanup": {"server_shutdown": True},
        "checkpoint_identity_sha256": "a" * 64,
        "runtime_identity_sha256": "b" * 64,
        "requested_recipe": {
            "precision": precision,
            "graph_capture_sizes": list(range(1, 65)),
            "max_num_seqs": 64,
            "max_model_len": 21504,
            "online_quant_config": {"global_quant_config": "mxfp4_2d", "exclude_layer": ["lm_head"]} if precision == "mxfp4" else None,
        },
        "effective_config": {"max_num_seqs": 64, "max_model_len": 21504, "online_quant_config": {"global_quant_config": "mxfp4_2d", "exclude_layer": ["lm_head"]} if precision == "mxfp4" else None},
        "generation_policy": {"do_sample": False, "ignore_eos": True, "output_tokens": 256, "classification": "diagnostic_only"},
        "checkpoint": {"config_sha256": "c" * 64, "shard_sha256": {"model-00001.safetensors": "d" * 64}},
        "worker_inventory": {
            "status": "complete",
            "target_names": target_names,
            "selected_layer_names": contract.expected_selected_layer_names(),
            "precision_quantized_module_count": 144 if quantized else 0,
            "modules": inventory_modules,
            "lm_head": {"mxfp4_2d": False, "weight_dtype": "torch.bfloat16", "weight_storage_bytes": 1024},
        },
        "weight_sync": {"status": "complete", "load_weights_calls": 1, "worker_update_completions": 2, "updated_parameter_count": 10, "transport_method": "update_weights_from_shm", "bucket_update_counts": {"update_weights_from_shm": 2}},
        "short_refit_check": {
            "prompt_sha256": "e" * 64,
            "pre_refit": {"output_token_count": 2, "output_sha256": "f" * 64},
            "post_refit": {"output_token_count": 2, "output_sha256": "f" * 64},
        },
        "public_shm_refit_call": {
            "method": "AsyncLLMEngine.load_weights",
            "source": "same read-only model_path safetensors iterator",
            "bucket_size_mb": 2048,
            "num_gpus": 1,
            "mode": "shm",
            "status": "returned_successfully",
        },
        "graph_receipt": {"configured_capture_sizes": list(range(1, 65)), "observed_capture_sizes": [64], "replays_by_phase": replay_phases},
        "contexts": contexts,
    }


class ContractTests(unittest.TestCase):
    def test_arm_precision_mapping_is_abba_order(self):
        self.assertEqual([contract.arm_precision(arm) for arm in contract.ARMS], ["bf16", "mxfp4", "mxfp4", "bf16"])

    def test_plan_freezes_two_contexts_and_fixed_generation_schedule(self):
        plan = contract.case_plan()
        self.assertEqual([row["context_tokens"] for row in plan], [2048, 8192])
        self.assertTrue(all(row["batch_size"] == 64 and row["output_tokens"] == 256 for row in plan))
        self.assertTrue(all(row["requests"] == ["warmup", "timed", "timed", "timed"] for row in plan))
        self.assertEqual(contract.graph_capture_sizes(), list(range(1, 65)))

    def test_cell_contract_accepts_a_complete_bf16_diagnostic(self):
        contract.validate_cell(sample_cell("A1"), expected_arm="A1")

    def test_cell_contract_rejects_mxfp4_recipe_on_bf16_arm(self):
        cell = sample_cell("A1")
        cell["requested_recipe"]["online_quant_config"] = {"global_quant_config": "mxfp4_2d"}
        with self.assertRaisesRegex(RuntimeError, "BF16|precision"):
            contract.validate_cell(cell)

    def test_cell_contract_rejects_wrong_fixed_output_length(self):
        cell = sample_cell("B1")
        cell["contexts"][0]["requests"][1]["output_token_count"][0] = 255
        with self.assertRaisesRegex(RuntimeError, "256"):
            contract.validate_cell(cell)

    def test_cell_contract_keeps_ignore_eos_out_of_final_claims(self):
        cell = sample_cell("B1")
        cell["generation_policy"]["classification"] = "final_acceptance"
        with self.assertRaisesRegex(RuntimeError, "diagnostic"):
            contract.validate_cell(cell)

    def test_cell_contract_rejects_same_checkpoint_refit_output_change(self):
        cell = sample_cell("A1")
        cell["short_refit_check"]["post_refit"]["output_sha256"] = "0" * 64
        with self.assertRaisesRegex(RuntimeError, "changed"):
            contract.validate_cell(cell)

    def test_pair_contract_checks_checkpoint_and_identical_prompt_hashes(self):
        cells = [sample_cell(arm) for arm in contract.ARMS]
        summary = contract.summarize_pair(cells)
        self.assertEqual(summary["status"], "descriptive_single_abba_block")
        cells[2]["checkpoint_identity_sha256"] = "f" * 64
        with self.assertRaisesRegex(RuntimeError, "checkpoint|identity"):
            contract.summarize_pair(cells)


if __name__ == "__main__":
    unittest.main()

