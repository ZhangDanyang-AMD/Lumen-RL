from __future__ import annotations

import ast
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import gate_contract
import model_gate_driver


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _worker_receipt(generation: int, addresses: dict[str, dict[str, int]]) -> dict:
    names = [f"model.layers.{i}.self_attn.qkv_proj" for i in range(36)]
    names += [f"model.layers.{i}.self_attn.o_proj" for i in range(36)]
    dispatch = {
        name: {
            "strategy": "asm",
            "wrapper": "aiter.ops.gemm_op_a4w4.gemm_a4w4_asm",
            "kernel_name": gate_contract.EXPECTED_KERNEL,
            "shape": [32768, 6144 if name.endswith("qkv_proj") else 4096, 4096],
            "generation": generation,
            "status": "wrapper_returned",
        }
        for name in names
    }
    return {
        "rank": 0,
        "pid": 4321,
        "refit_installed": True,
        "refit_generation": None if generation == 0 else generation,
        "mxfp4_2d_target_count": 144,
        "native_model_gate_storage": addresses,
        "native_mxfp4_caller": {
            "enabled": True,
            "generation": generation,
            "pending_generation": None,
            "failed_closed": False,
            "registered_layers": 72,
            "counters": {"asm_hit": 72, "plain_capture": 72, "plain_shape": 0},
            "last_dispatch_by_registered_layer": dispatch,
        },
    }


def _asm_plain_compare() -> dict:
    return {
        "schema": "native-mxfp4-asm-plain-output-compare-v1",
        "phase": "m32768_prefill",
        "status": "complete",
        "unexpected_asm_dispatch_calls": 0,
        "projections": {
            projection: {
                "asm_dispatch_calls": 36,
                "unique_layers": 36,
                "duplicate_layer_calls": 0,
                "plain_calls": 36,
                "compared_calls": 36,
                "exact_equal_calls": 36,
                "finite_calls": 36,
                "unexpected_shape_calls": 0,
                "wrong_generation_calls": 0,
                "max_abs_diff": 0.0,
                "rms_abs_diff": 0.0,
                "output_elements": 36 * 32768 * n,
                "shape": [32768, n, 4096],
                "layer_names": sorted(f"model.layers.{i}.self_attn.{projection}" for i in range(36)),
            }
            for projection, n in (("qkv_proj", 6144), ("o_proj", 4096))
        },
    }


def _addresses() -> dict[str, dict[str, int]]:
    return {
        f"model.layers.{i}.{projection}": {
            "weight": i * 10 + 1,
            "scale": i * 10 + 2,
            "prepared_weight": i * 10 + 3,
            "prepared_scale": i * 10 + 4,
        }
        for i in range(36)
        for projection in ("self_attn.qkv_proj", "self_attn.o_proj")
    }


class CandidateManifestTests(unittest.TestCase):
    def test_accepts_manifest_only_when_pinned_and_every_listed_file_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = root / "native_caller.py"
            payload.write_text("frozen candidate bytes", encoding="utf-8")
            manifest = {
                "schema": "native-mxfp4-native-caller-candidate-manifest-v1",
                "enabled_by_default": False,
                "candidate_files_sha256": {"native_caller.py": _digest(payload)},
            }
            manifest_path = root / "candidate_manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            expected = _digest(manifest_path)

            verified = gate_contract.verify_candidate_manifest(root, expected)

            self.assertEqual(verified["candidate_files_sha256"], manifest["candidate_files_sha256"])

    def test_rejects_changed_candidate_bytes_even_when_manifest_hash_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = root / "native_caller.py"
            payload.write_text("original", encoding="utf-8")
            manifest = {
                "schema": "native-mxfp4-native-caller-candidate-manifest-v1",
                "enabled_by_default": False,
                "candidate_files_sha256": {"native_caller.py": _digest(payload)},
            }
            manifest_path = root / "candidate_manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            expected = _digest(manifest_path)
            payload.write_text("edited", encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "candidate file hash mismatch"):
                gate_contract.verify_candidate_manifest(root, expected)


class PinnedRecipeSourceTests(unittest.TestCase):
    def test_accepts_only_exact_pinned_recipe_files_under_the_source_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "final-base-longrun.yaml"
            generator = root / "rl2_make_final_config.py"
            base.write_text("approved base bytes", encoding="utf-8")
            generator.write_text("approved generator bytes", encoding="utf-8")
            hashes = {
                "final_base_config": gate_contract.sha256_file(base),
                "final_config_generator": gate_contract.sha256_file(generator),
            }

            paths, actual = model_gate_driver._pinned_recipe_identity(
                root,
                {
                    "final_base_config": base,
                    "final_config_generator": generator,
                },
                hashes,
            )

            self.assertEqual(paths["final_base_config"], str(base.resolve()))
            self.assertEqual(actual, hashes)

    def test_rejects_generated_train_config_as_generator_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            generated = root / "train-config.yaml"
            generator = root / "rl2_make_final_config.py"
            generated.write_text("generated MX arm bytes", encoding="utf-8")
            generator.write_text("approved generator bytes", encoding="utf-8")
            hashes = {
                "final_base_config": gate_contract.sha256_file(generated),
                "final_config_generator": gate_contract.sha256_file(generator),
            }

            with self.assertRaisesRegex(RuntimeError, "final-base-longrun.yaml"):
                model_gate_driver._pinned_recipe_identity(
                    root,
                    {
                        "final_base_config": generated,
                        "final_config_generator": generator,
                    },
                    hashes,
                )

    def test_maps_pinned_final_serving_values_and_only_the_b1_graph_delta(self):
        generated = {
            "policy": {
                "generation": {
                    "atom_cfg": {
                        "tensor_parallel_size": 1,
                        "gpu_memory_utilization": 0.30,
                        "enable_prefix_caching": False,
                        "kv_cache_dtype": "bf16",
                        "online_quant_config": {
                            "global_quant_config": "mxfp4_2d",
                            "exclude_layer": ["lm_head"],
                        },
                        "engine_kwargs": {
                            "enforce_eager": False,
                            "compilation_config": {"level": 0, "cudagraph_capture_sizes": [1]},
                        },
                    },
                    "vllm_cfg": {
                        "gpu_memory_utilization": 0.30,
                        "max_num_batched_tokens": 32768,
                        "max_num_seqs": 64,
                        "enforce_eager": False,
                        "enable_chunked_prefill": True,
                        "max_model_len": 21504,
                        "quantization": "",
                        "trust_remote_code": False,
                    },
                }
            },
            "quantization": {"rollout": {"precision": "mxfp4"}},
        }

        derived = model_gate_driver._derive_serving_engine_config(generated)

        self.assertEqual(derived["tensor_parallel_size"], 1)
        self.assertEqual(derived["gpu_memory_utilization"], 0.30)
        self.assertEqual(derived["max_num_batched_tokens"], 32768)
        self.assertEqual(derived["max_model_len"], 21504)
        self.assertEqual(derived["online_quant_config"]["exclude_layer"], ["lm_head"])
        self.assertEqual(derived["compilation_config"]["cudagraph_capture_sizes"], [1])

    def test_rejects_final_graph_sweep_as_the_b1_integration_config(self):
        generated = {
            "policy": {
                "generation": {
                    "atom_cfg": {
                        "tensor_parallel_size": 1,
                        "online_quant_config": {
                            "global_quant_config": "mxfp4_2d",
                            "exclude_layer": ["lm_head"],
                        },
                        "engine_kwargs": {
                            "enforce_eager": False,
                            "compilation_config": {"level": 0, "cudagraph_capture_sizes": [1, 2]},
                        },
                    },
                    "vllm_cfg": {"quantization": "", "enforce_eager": False},
                }
            },
            "quantization": {"rollout": {"precision": "mxfp4"}},
        }
        with self.assertRaisesRegex(RuntimeError, "B1 graph capture"):
            model_gate_driver._derive_serving_engine_config(generated)


class EvidenceContractTests(unittest.TestCase):
    def setUp(self):
        self.addresses = _addresses()
        self.startup = {
            "event": "worker_startup",
            "pid": 4321,
            "worker_class": "atom.rollout.model_runner_ext.RLHFModelRunner",
            "rank": 0,
            "world_size": 1,
            "model_config_sha256": gate_contract.PINNED_MODEL_CONFIG_SHA256,
            "inventory_target_count": 144,
            "registered_qkv_o_count": 72,
            "target_names": gate_contract.EXPECTED_TARGET_NAMES,
            "selected_layer_names": gate_contract.EXPECTED_SELECTED_NAMES,
            "projection_counts": {"qkv_proj": 36, "o_proj": 36},
            "candidate_enabled": True,
            "candidate_manifest_sha256": gate_contract._EXPECTED_CANDIDATE_MANIFEST_SHA256,
            "source_hashes": {
                key: gate_contract._GATE_MANIFEST["source_sha256"][key]
                for key in gate_contract._WORKER_SOURCE_KEYS
            },
        }
        self.graph_events = [
            {"event": "capture", "graph_type": "ReqGraph", "key": [1, 0], "phase": "pre_refit", "segments": 1, "pid": 4321},
            {"event": "replay", "graph_type": "ReqGraph", "key": [1, 0], "phase": "pre_refit_replay", "segments": 1, "pid": 4321},
            {"event": "replay", "graph_type": "ReqGraph", "key": [1, 0], "phase": "post_refit", "segments": 1, "pid": 4321},
        ]

    def test_accepts_real_worker_refit_graph_and_prefill_receipts(self):
        prefill = _worker_receipt(1, self.addresses)
        prefill["native_model_gate_asm_plain_compare"] = _asm_plain_compare()
        result = gate_contract.validate_gate_evidence(
            startup_events=[self.startup],
            graph_events=self.graph_events,
            pre_refit_workers=[_worker_receipt(0, self.addresses)],
            post_refit_workers=[_worker_receipt(1, self.addresses)],
            pre_refit_token_ids=[17, 23],
            post_refit_token_ids=[17, 23],
            prefill_workers=[prefill],
        )

        self.assertEqual(result["status"], "valid_complete_pass")
        self.assertEqual(result["refit_generation"], 1)
        self.assertEqual(result["m32768_asm_plain_exact_equal_layers"], 72)

    def test_accepts_actual_engine_startup_capture_with_public_replays(self):
        self.graph_events[0]["phase"] = "startup"
        self.test_accepts_real_worker_refit_graph_and_prefill_receipts()

    def test_rejects_public_replays_without_prior_capture(self):
        self.graph_events = self.graph_events[1:]
        with self.assertRaisesRegex(RuntimeError, "no pre-refit capture"):
            self.test_accepts_real_worker_refit_graph_and_prefill_receipts()

    def test_rejects_missing_real_asm_plain_output_comparison(self):
        with self.assertRaisesRegex(RuntimeError, "ASM/plain output comparison"):
            gate_contract.validate_gate_evidence(
                startup_events=[self.startup],
                graph_events=self.graph_events,
                pre_refit_workers=[_worker_receipt(0, self.addresses)],
                post_refit_workers=[_worker_receipt(1, self.addresses)],
                pre_refit_token_ids=[17, 23],
                post_refit_token_ids=[17, 23],
                prefill_workers=[_worker_receipt(1, self.addresses)],
            )

    def test_rejects_incomplete_nonfinite_or_different_asm_plain_outputs(self):
        invalid = [
            ("compared_calls", 35),
            ("unique_layers", 35),
            ("plain_calls", 35),
            ("finite_calls", 35),
            ("exact_equal_calls", 35),
            ("duplicate_layer_calls", 1),
            ("max_abs_diff", 0.125),
            ("rms_abs_diff", 0.01),
            ("layer_names", ["model.layers.0.self_attn.qkv_proj"] * 36),
        ]
        for key, value in invalid:
            with self.subTest(key=key):
                prefill = _worker_receipt(1, self.addresses)
                comparison = _asm_plain_compare()
                comparison["projections"]["qkv_proj"][key] = value
                prefill["native_model_gate_asm_plain_compare"] = comparison
                with self.assertRaisesRegex(RuntimeError, "ASM/plain output comparison"):
                    gate_contract.validate_gate_evidence(
                        startup_events=[self.startup],
                        graph_events=self.graph_events,
                        pre_refit_workers=[_worker_receipt(0, self.addresses)],
                        post_refit_workers=[_worker_receipt(1, self.addresses)],
                        pre_refit_token_ids=[17, 23],
                        post_refit_token_ids=[17, 23],
                        prefill_workers=[prefill],
                    )

    def test_rejects_synthetic_or_partial_refit_count(self):
        broken = _worker_receipt(1, self.addresses)
        broken["mxfp4_2d_target_count"] = 143
        broken["native_mxfp4_caller"]["generation"] = 1

        with self.assertRaisesRegex(RuntimeError, "144"):
            gate_contract.validate_gate_evidence(
                startup_events=[self.startup],
                graph_events=self.graph_events,
                pre_refit_workers=[_worker_receipt(0, self.addresses)],
                post_refit_workers=[broken],
                pre_refit_token_ids=[17, 23],
                post_refit_token_ids=[17, 23],
                prefill_workers=[_worker_receipt(1, self.addresses)],
            )

    def test_rejects_direct_caller_graph_without_reqgraph_replay(self):
        direct_graph = [
            {"event": "capture", "graph_type": "DirectCallerGraph", "key": [1, 0], "phase": "pre_refit", "segments": 1, "pid": 4321},
            {"event": "replay", "graph_type": "DirectCallerGraph", "key": [1, 0], "phase": "post_refit", "segments": 1, "pid": 4321},
        ]

        with self.assertRaisesRegex(RuntimeError, "ReqGraph"):
            gate_contract.validate_gate_evidence(
                startup_events=[self.startup],
                graph_events=direct_graph,
                pre_refit_workers=[_worker_receipt(0, self.addresses)],
                post_refit_workers=[_worker_receipt(1, self.addresses)],
                pre_refit_token_ids=[17, 23],
                post_refit_token_ids=[17, 23],
                prefill_workers=[_worker_receipt(1, self.addresses)],
            )

    def test_rejects_changed_storage_or_changed_model_output(self):
        changed_addresses = _addresses()
        changed_addresses["model.layers.0.self_attn.qkv_proj"]["prepared_weight"] += 1
        with self.assertRaisesRegex(RuntimeError, "storage addresses"):
            gate_contract.validate_gate_evidence(
                startup_events=[self.startup],
                graph_events=self.graph_events,
                pre_refit_workers=[_worker_receipt(0, self.addresses)],
                post_refit_workers=[_worker_receipt(1, changed_addresses)],
                pre_refit_token_ids=[17, 23],
                post_refit_token_ids=[17, 23],
                prefill_workers=[_worker_receipt(1, changed_addresses)],
            )

        with self.assertRaisesRegex(RuntimeError, "same-checkpoint outputs differ"):
            gate_contract.validate_gate_evidence(
                startup_events=[self.startup],
                graph_events=self.graph_events,
                pre_refit_workers=[_worker_receipt(0, self.addresses)],
                post_refit_workers=[_worker_receipt(1, self.addresses)],
                pre_refit_token_ids=[17, 23],
                post_refit_token_ids=[17, 24],
                prefill_workers=[_worker_receipt(1, self.addresses)],
            )


class PublicApiContractTests(unittest.TestCase):
    def test_driver_uses_real_async_engine_and_public_weight_sync_methods(self):
        source_path = Path(__file__).with_name("model_gate_driver.py")
        source = source_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        attributes = {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
        }
        calls = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }

        self.assertIn("ATOMRayServer", source)
        self.assertIn("load_weights", calls)
        self.assertIn("generate", calls)
        self.assertIn("generate_batch", calls)
        self.assertIn("get_refit_and_c1_receipts", calls)
        self.assertIn("mode", source)
        self.assertIn("shm", source)
        self.assertNotIn("gemm_a4w4_asm", attributes)
        self.assertNotIn("NativeMxfp4Caller(", source)


if __name__ == "__main__":
    unittest.main()
