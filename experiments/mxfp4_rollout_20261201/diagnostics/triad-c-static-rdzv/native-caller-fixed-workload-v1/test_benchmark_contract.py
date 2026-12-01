import unittest
import asyncio
import io
import json
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import benchmark_driver

from benchmark_contract import (
    ABBA_ARMS,
    arm_candidate_opt_in,
    summarize_abba_block,
    validate_cell_result,
    validate_outputs,
    validate_single_output,
)


def _cell(arm="A1", strategy="plain"):
    names = [
        f"model.layers.{layer}.self_attn.{projection}"
        for layer in range(36)
        for projection in ("qkv_proj", "o_proj")
    ]
    requests = []
    for request_index in range(4):
        requests.append({
            "role": "warmup" if request_index == 0 else "timed",
            "wall_ms": 100.0 + request_index,
            "started_unix_ns": 1_000_000 + request_index * 1000,
            "finished_unix_ns": 1_000_500 + request_index * 1000,
            "output_token_count": [1, 1],
            "prompt_sha256": ["a" * 64, "d" * 64],
            "output_sha256": ["b" * 64, "c" * 64],
        })
    samples = [
        {
            "request_index": request_index,
            "name": name,
            "m": 32768,
            "n": 6144 if name.endswith("qkv_proj") else 4096,
            "k": 4096,
            "generation": 1,
            "dispatch_strategy": strategy,
            "phase": "prefill_warmup" if request_index == 0 else f"prefill_timed_{request_index - 1}",
            "component": "prefill",
            "cuda_event_ms": 1.0,
        }
        for request_index in range(4)
        for name in names
    ] + [
        {
            "request_index": request_index,
            "name": name,
            "m": 2,
            "n": 6144 if name.endswith("qkv_proj") else 4096,
            "k": 4096,
            "generation": 1,
            "dispatch_strategy": "plain",
            "phase": "prefill_warmup" if request_index == 0 else f"prefill_timed_{request_index - 1}",
            "component": "decode_tail",
            "cuda_event_ms": 0.1,
        }
        for request_index in range(4)
        for name in names
    ]
    return {
        "schema": "native-caller-fixed-workload-cell-v1",
        "status": "complete",
        "arm": arm,
        "refit_generation": 1,
        "candidate_enabled": strategy == "asm",
        "prompt_lengths": [16384, 16384],
        "model_config_sha256": "e" * 64,
        "candidate_manifest_sha256": "f" * 64,
        "requested_engine_config": {
            "tensor_parallel_size": 1,
            "max_num_batched_tokens": 32768,
            "online_quant_config": {"global_quant_config": "mxfp4_2d", "exclude_layer": ["lm_head"]},
        },
        "selected_gpu": {
            "uuid": "32a6661453f47532", "pci": "0000:75:00.0", "arch": "gfx950", "map_sha256": "9" * 64,
        },
        "runtime": {
            "image_expected": "sha256:image",
            "outer_image_attestation": "sha256:image",
            "source_hashes": {"model_runner": "1" * 64, "native_quant_main": "2" * 64},
        },
        "model_source_receipt": {
            "source_asset": "Qwen3-8B-Base", "image_id": "sha256:image",
            "mount_read_only": True, "outer_mount_verified": True,
        },
        "final_recipe_receipt": {
            "source_base_yaml_sha256": "a" * 64,
            "source_generator_sha256": "d" * 64,
            "source_serving_fields": {"rollout_precision": "mxfp4"},
        },
        "public_b1_replay_request": {
            "phase": "post_refit_public_b1", "output_token_count": 2,
            "wall_ms": 7.5, "started_unix_ns": 10_000, "finished_unix_ns": 17_500,
            "prompt_sha256": ["6" * 64], "output_sha256": ["7" * 64],
        },
        "effective_engine_config": {"kv_cache_config": {"num_blocks": 128}},
        "cleanup": {"server_shutdown": True},
        "startup_workers": [{
            "rank": 0,
            "mxfp4_2d_target_count": 144,
            "refit_installed": True,
            "refit_generation": None,
            "native_mxfp4_caller": ({"enabled": True, "generation": 0, "registered_layers": 72} if strategy == "asm" else None),
        }],
        "post_refit_workers": [{
            "rank": 0,
            "mxfp4_2d_target_count": 144,
            "refit_installed": True,
            "refit_generation": 1,
            "native_mxfp4_caller": ({"enabled": True, "generation": 1, "registered_layers": 72} if strategy == "asm" else None),
        }],
        "final_workers": [{
            "rank": 0,
            "mxfp4_2d_target_count": 144,
            "refit_installed": True,
            "refit_generation": 1,
            "native_mxfp4_caller": ({"enabled": True, "generation": 1, "registered_layers": 72} if strategy == "asm" else None),
            "native_caller_fixed_workload": {"samples": samples},
        }],
        "worker_startup_event": {
            "candidate_enabled": strategy == "asm",
            "selected_layer_count": 72,
            "selected_layer_names": names,
        },
        "requests": requests,
        "worker_samples": samples,
        "worker_dispatch_receipt": {"samples": samples},
        "registered_layers": names,
        "graph_events": [
            {"event": "capture", "graph_type": "ReqGraph", "key": [1, 0], "phase": "startup"},
            {"event": "replay", "graph_type": "ReqGraph", "key": [1, 0], "phase": "post_refit_public_b1"},
        ],
    }


class BenchmarkContractTests(unittest.TestCase):
    def test_arm_policy_enables_candidate_only_for_b_arms(self):
        self.assertEqual(ABBA_ARMS, ("A1", "B1", "B2", "A2"))
        self.assertIsNone(arm_candidate_opt_in("A1"))
        self.assertEqual(arm_candidate_opt_in("B1"), "1")
        with self.assertRaises(ValueError):
            arm_candidate_opt_in("C1")

    def test_prefill_outputs_require_two_rows_with_one_token_each(self):
        self.assertEqual(validate_outputs([{"token_ids": [7]}, {"token_ids": [9]}]), [[7], [9]])
        with self.assertRaisesRegex(RuntimeError, "exactly two"):
            validate_outputs([{"token_ids": [7]}])
        with self.assertRaisesRegex(RuntimeError, "exactly 1"):
            validate_outputs([{"token_ids": [7, 8]}, {"token_ids": [9]}])

    def test_cell_requires_full_post_refit_actual_m32768_dispatch_coverage(self):
        validate_cell_result(_cell(), expected_arm="A1")
        bad = _cell()
        bad["worker_samples"][0]["m"] = 16384
        with self.assertRaisesRegex(RuntimeError, "32768"):
            validate_cell_result(bad, expected_arm="A1")
        bad = _cell()
        bad["worker_samples"][0]["dispatch_strategy"] = "asm"
        with self.assertRaisesRegex(RuntimeError, "plain"):
            validate_cell_result(bad, expected_arm="A1")
        bad = _cell()
        bad["worker_samples"] = [row for row in bad["worker_samples"] if row["m"] != 2]
        with self.assertRaisesRegex(RuntimeError, "M=2"):
            validate_cell_result(bad, expected_arm="A1")

    def test_candidate_arm_requires_all_selected_layers_to_hit_asm(self):
        validate_cell_result(_cell("B1", "asm"), expected_arm="B1")
        bad = _cell("B1", "asm")
        bad["worker_samples"][0]["dispatch_strategy"] = "plain"
        with self.assertRaisesRegex(RuntimeError, "asm"):
            validate_cell_result(bad, expected_arm="B1")

    def test_one_abba_block_reports_descriptive_effect_without_confidence_interval(self):
        cells = []
        for arm, wall in zip(ABBA_ARMS, (100.0, 90.0, 92.0, 102.0)):
            cell = _cell(arm, "asm" if arm.startswith("B") else "plain")
            for request_index, row in enumerate(cell["requests"]):
                row["wall_ms"] = wall
                row["started_unix_ns"] = 20_000 + int(wall) * 1000 + request_index * 1000
                row["finished_unix_ns"] = row["started_unix_ns"] + 900
            cells.append(cell)
        result = summarize_abba_block(cells)
        self.assertEqual(result["status"], "descriptive_single_block")
        self.assertAlmostEqual(result["baseline_median_wall_ms"], 101.0)
        self.assertAlmostEqual(result["candidate_median_wall_ms"], 91.0)
        self.assertAlmostEqual(result["candidate_minus_baseline_wall_ms"], -10.0)
        self.assertAlmostEqual(result["baseline_median_m32768_qkv_o_event_ms"], 72.0)
        self.assertAlmostEqual(result["candidate_median_m2_qkv_o_event_ms"], 7.2)
        self.assertAlmostEqual(result["baseline_median_selected_qkv_o_total_event_ms"], 79.2)
        self.assertEqual(result["effective_engine_config_dynamic_differences"], [])
        self.assertNotIn("confidence_interval", result)
        with self.assertRaisesRegex(RuntimeError, "exactly one each"):
            summarize_abba_block(cells[:3])

    def test_stable_identity_accepts_realistic_per_cell_dynamic_receipt_differences(self):
        cells = []
        for arm, block_count in zip(ABBA_ARMS, (128, 127, 126, 129)):
            cell = _cell(arm, "asm" if arm.startswith("B") else "plain")
            cell["effective_engine_config"]["kv_cache_config"]["num_blocks"] = block_count
            cell["final_recipe_receipt"]["generated_config_sha256"] = (str(block_count % 10) * 64)
            cell["model_source_receipt"]["container_path"] = f"/container/model-{arm}"
            cells.append(cell)

        result = summarize_abba_block(cells)

        self.assertEqual(len(result["effective_engine_config_dynamic_differences"]), 1)
        self.assertEqual(
            result["effective_engine_config_dynamic_differences"][0]["path"],
            "kv_cache_config.num_blocks",
        )
        self.assertEqual(result["stable_identity"]["gpu"]["uuid"], "32a6661453f47532")

        cells[2]["runtime"]["image_expected"] = "sha256:other-image"
        cells[2]["model_source_receipt"]["image_id"] = "sha256:other-image"
        with self.assertRaisesRegex(RuntimeError, "stable identity fields"):
            summarize_abba_block(cells)

    def test_cell_requires_separate_post_refit_b1_graph_replay(self):
        cell = _cell("B1", "asm")
        cell["graph_events"] = [
            {"event": "capture", "graph_type": "ReqGraph", "key": [1, 0], "phase": "engine_startup"},
            {"event": "replay", "graph_type": "ReqGraph", "key": [1, 0], "phase": "prefill_timed_0"},
        ]
        with self.assertRaisesRegex(RuntimeError, "post-refit public B1"):
            validate_cell_result(cell, expected_arm="B1")

    def test_async_driver_promotes_pending_receipt_only_after_validation(self):
        async def pending_result(arm, _model, _output):
            cell = _cell(arm, "asm" if arm.startswith("B") else "plain")
            cell["status"] = "captured_pending_validation"
            return cell

        async def invalid_pending_result(arm, _model, _output):
            cell = _cell(arm, "asm" if arm.startswith("B") else "plain")
            cell["status"] = "captured_pending_validation"
            cell["public_b1_replay_request"]["output_token_count"] = 1
            return cell

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "cell.json"
            with mock.patch.object(benchmark_driver, "_run_arm", new=pending_result):
                with redirect_stdout(io.StringIO()):
                    status = asyncio.run(benchmark_driver._async_main("A1", Path(temp), output))
            self.assertEqual(status, 0)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["status"], "complete")

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "cell.json"
            with mock.patch.object(benchmark_driver, "_run_arm", new=invalid_pending_result):
                with redirect_stdout(io.StringIO()):
                    status = asyncio.run(benchmark_driver._async_main("A1", Path(temp), output))
            self.assertEqual(status, 1)
            failed = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(failed["status"], "failed")
            self.assertIn("exactly two tokens", failed["error"])


if __name__ == "__main__":
    unittest.main()
