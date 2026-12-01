"""CPU contract tests for the private C actor-logprob adapter."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

from actor_logprob_adapter import (
    private_result_payload,
    response_logprob_values,
    tokenizer_asset_hashes,
    _validate_read_only_helper,
    _check_actor_environment,
    _validate_actor_config,
    validate_live_precision_inventory,
    validate_schedule,
    write_private_result,
    _validate_mxfp4_operand_signature,
)


def token_hash(values):
    import struct

    return hashlib.sha256(b"".join(struct.pack("<I", value) for value in values)).hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def schedule():
    prompt = [1, 2, 3]
    response = [4, 2]
    serving = {
        "engine_kwargs": {"compilation_config": {"cudagraph_capture_sizes": list(range(1, 65))}},
        "native_env": {
            "LUMENRL_ATOM_OP_ALIGNMENT": "0",
            "LUMEN_ATOM_MAIN_AITER_COMPAT": "0",
            "LUMEN_ATOM_NATIVE_MXFP4_GRAPH": "1",
            "LUMEN_ATOM_MXFP4_2D": "1",
            "ATOM_FORCE_ATTN_TRITON": "0",
            "ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM": "1",
            "LUMEN_FAST_QUANT_DISPATCH": "1",
        },
    }
    tokenizer_files = {"tokenizer.json": hashlib.sha256(b"tokenizer fixture").hexdigest()}
    checkpoint_manifest = {
        "artifacts": {"config.json": hashlib.sha256(b"model config fixture").hexdigest()},
        "shards": {"model-00001.safetensors": hashlib.sha256(b"checkpoint fixture").hexdigest()},
    }
    runtime_manifest = {"image": "sha256:" + "e" * 64, "source_hashes": {"aiter_gemm": "f" * 64}}
    identities = {
        "checkpoint_identity_sha256": canonical_hash(checkpoint_manifest),
        "model_config_sha256": checkpoint_manifest["artifacts"]["config.json"],
        "runtime_identity_sha256": canonical_hash(runtime_manifest),
    }
    identities["tokenizer_identity_sha256"] = canonical_hash(tokenizer_files)
    return {
        "schema": "mx-logprob-triad-schedule-v1",
        "run_id": "triad-unit-test",
        "scratch_root": "C:/private/triad",
        "arm": "mxfp4_native",
        "prompt_token_ids": prompt,
        "response_token_ids": response,
        "prompt_token_ids_sha256": token_hash(prompt),
        "response_token_ids_sha256": token_hash(response),
        "attention_mask": [1, 1, 1, 1, 1],
        "temperature": 1.0,
        "top_k": -1,
        "top_p": 1.0,
        "max_new_tokens": 256,
        "eos_token_id": 2,
        "identity": identities,
        "checkpoint_manifest": checkpoint_manifest,
        "runtime_identity_manifest": runtime_manifest,
        "tokenizer_files_sha256": tokenizer_files,
        "tokenizer_asset_manifest_schema": "hf-tokenizer-assets-v1",
        "serving_config": serving,
        "serving_config_sha256": canonical_hash(serving),
        "serving_graph_size": 64,
    }


class _Tensor:
    def __init__(self, shape, dtype, nbytes, name="weight"):
        self.shape = shape
        self.dtype = dtype
        self._nbytes = nbytes
        self.name = name

    def numel(self):
        count = 1
        for dim in self.shape:
            count *= dim
        return count

    def element_size(self):
        return self._nbytes // max(self.numel(), 1)


class _Module:
    def __init__(self, name, quantized=False, lm_head=False):
        self.name = name
        self.weight = _Tensor((32, 32), "torch.bfloat16", 2048)
        self._quant_enabled = quantized
        self._quant_scaling_type = "mxfp4" if quantized else None
        self._lumen_scaling_type = "mxfp4" if quantized else None
        self._lumen_quantize_activation = quantized
        self._lumen_block_size = 32 if quantized else None
        self._quant_manager = object() if quantized else None
        self._lumen_scaling_manager = object() if quantized else None
        self.register_forward_pre_hook = lambda *_args, **_kwargs: object()


class _FakeModel:
    def __init__(self, quantized=True, include_all=True):
        self.rows = []
        targets = [
            f"model.layers.0.{suffix}.weight"
            for suffix in (
                "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
            )
        ]
        for name in targets if include_all else targets[:-1]:
            self.rows.append((name[:-7], _Module(name, quantized=quantized)))
        self.rows.append(("lm_head", _Module("lm_head", quantized=False, lm_head=True)))

    def named_modules(self):
        return iter([("", self), *self.rows])


class ActorLogprobAdapterTests(unittest.TestCase):
    def test_validates_unified_private_schedule_and_shifted_response_positions(self):
        payload = schedule()

        result = validate_schedule(payload)

        self.assertEqual(result.prompt_token_ids, (1, 2, 3))
        self.assertEqual(result.response_token_ids, (4, 2))
        self.assertEqual(result.input_ids, (1, 2, 3, 4, 2))
        self.assertEqual(result.response_logprob_positions, (2, 3))
        self.assertEqual(result.serving_graph_size, 64)
        self.assertEqual(result.identity["checkpoint_identity_sha256"], canonical_hash(result.checkpoint_manifest))

    def test_batch_one_schedule_requires_an_all_real_attention_mask(self):
        payload = schedule()
        payload["attention_mask"][0] = 0
        with self.assertRaisesRegex(ValueError, "attention_mask"):
            validate_schedule(payload)

    def test_rejects_private_schedule_hash_sampling_or_identity_mismatch(self):
        corruptors = (
            lambda row: row.update(prompt_token_ids_sha256="0" * 64),
            lambda row: row.update(temperature=0.8),
            lambda row: row.update(top_k=32),
            lambda row: row["identity"].update(tokenizer_identity_sha256="bad"),
            lambda row: row.update(serving_config_sha256="0" * 64),
        )
        for corrupt in corruptors:
            with self.subTest(corrupt=corrupt):
                payload = schedule()
                corrupt(payload)
                with self.assertRaises(ValueError):
                    validate_schedule(payload)

    def test_rejects_tokenizer_manifest_schema_mismatch(self):
        payload = schedule()
        payload["tokenizer_asset_manifest_schema"] = "triad-tokenizer-assets-v1"

        with self.assertRaisesRegex(ValueError, "tokenizer asset manifest schema"):
            validate_schedule(payload)

    def test_accepts_production_packed_uint8_mxfp4_payload_and_scale_shapes(self):
        signature = {
            "dtypes": ["torch.uint8"] * 4,
            "shapes": [[4, 128], [256, 128], [4, 8], [256, 8]],
            "element_sizes": [1, 1, 1, 1],
        }

        _validate_mxfp4_operand_signature(signature)

    def test_rejects_wrong_mxfp4_payload_dtype_or_incompatible_shapes(self):
        valid = {
            "dtypes": ["torch.uint8"] * 4,
            "shapes": [[4, 128], [256, 128], [4, 8], [256, 8]],
            "element_sizes": [1, 1, 1, 1],
        }
        corruptors = (
            lambda row: row["dtypes"].__setitem__(0, "torch.float4_e2m1fn_x2"),
            lambda row: row["shapes"].__setitem__(1, [256, 64]),
            lambda row: row["shapes"].__setitem__(2, [4, 4]),
            lambda row: row["element_sizes"].__setitem__(0, 2),
        )
        for corrupt in corruptors:
            with self.subTest(corrupt=corrupt):
                signature = json.loads(json.dumps(valid))
                corrupt(signature)
                with self.assertRaises(ValueError):
                    _validate_mxfp4_operand_signature(signature)

    def test_extracts_only_shifted_response_logprobs(self):
        prepared = validate_schedule(schedule())
        shifted = [[-0.1, -0.2, -0.3, -0.4]]

        values = response_logprob_values(shifted, prepared)

        self.assertEqual(values, [-0.3, -0.4])
        with self.assertRaisesRegex(ValueError, "shape"):
            response_logprob_values([[-0.1, -0.2]], prepared)

    def test_recomputes_tokenizer_asset_manifest_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text("{}")
            (root / "tokenizer.json").write_bytes(b"tokenizer fixture")
            (root / "model.safetensors").write_bytes(b"not a tokenizer asset")
            actual = tokenizer_asset_hashes(root)
            self.assertEqual(actual, schedule()["tokenizer_files_sha256"])

    def test_helper_source_must_be_read_only_regular_absolute_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            helper = Path(tmp) / "forward_actor_log_probs.py"
            helper.write_text("# pinned helper")
            if os.name == "posix":
                with patch("actor_logprob_adapter.os.statvfs", return_value=SimpleNamespace(f_flag=0)):
                    with self.assertRaisesRegex(ValueError, "read-only mount"):
                        _validate_read_only_helper(helper)
                with patch("actor_logprob_adapter.os.statvfs", return_value=SimpleNamespace(f_flag=os.ST_RDONLY)):
                    self.assertEqual(_validate_read_only_helper(helper), helper.resolve())
            else:
                self.assertEqual(_validate_read_only_helper(helper), helper.resolve())

    def test_live_inventory_requires_all_qwen3_actor_mxfp4_targets_and_bf16_lm_head(self):
        report = validate_live_precision_inventory(_FakeModel(quantized=True), {"model_type": "qwen3", "num_hidden_layers": 1})

        self.assertEqual(report["precision"], "mxfp4_dynamic_from_fp32_or_bf16_actor_master")
        self.assertEqual(report["target_count"], 7)
        self.assertEqual(report["lm_head"]["weight_dtype"], "torch.bfloat16")
        with self.assertRaisesRegex(RuntimeError, "layout"):
            validate_live_precision_inventory(_FakeModel(quantized=True, include_all=False), {"model_type": "qwen3", "num_hidden_layers": 1})
        with self.assertRaisesRegex(RuntimeError, "markers"):
            validate_live_precision_inventory(_FakeModel(quantized=False), {"model_type": "qwen3", "num_hidden_layers": 1})

    def test_private_payload_omits_raw_ids_and_writer_uses_private_create(self):
        prepared = validate_schedule(schedule())
        receipt = private_result_payload(
            prepared,
            actor_config_sha256="b" * 64,
            actor_source_hashes={"lumenrl.workers.actor_worker": "c" * 64},
            precision_inventory={
                "status": "verified",
                "precision": "mxfp4_dynamic_from_fp32_or_bf16_actor_master",
                "target_count": 7,
                "layer_count": 1,
                "mxfp4_marker_count": 7,
                "activation_quantizer_marker_count": 7,
                "packed_weight_count": 0,
                "lm_head": {"mxfp4_marked": False, "weight_dtype": "torch.bfloat16"},
            },
            model_input={"sha256": "d" * 64, "shape": [1, 5]},
            model_output={"sha256": "e" * 64, "shape": [1, 5, 32]},
            response_log_probs=[-0.1, -0.2],
            dispatch_receipt={
                "counts": {"attempts": 5, "returns": 5, "exceptions": 0},
                "actual_operand_receipt": {
                    "calls": 5,
                    "operand_signatures": [
                        {
                            "dtypes": ["torch.uint8", "torch.uint8", "torch.uint8", "torch.uint8"],
                            "shapes": [[4, 128], [256, 128], [4, 8], [256, 8]],
                        }
                    ] * 5,
                },
            },
            compute_precision_receipt={
                "status": "verified",
                "target_count": 7,
                "lm_head_count": 1,
                "dtype": "torch.bfloat16",
            },
        )
        encoded = json.dumps(receipt)
        self.assertNotIn('"prompt_token_ids":', encoded)
        self.assertNotIn('"response_token_ids":', encoded)
        self.assertEqual(receipt["private_response_log_probs"], [-0.1, -0.2])
        self.assertEqual(receipt["verified_tokenizer_identity"]["matcher"], "hf-tokenizer-assets-v1")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c-private.json"
            write_private_result(path, receipt)
            self.assertEqual(json.loads(path.read_text())["schema"], "mx-logprob-triad-actor-c-private-v1")
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            with self.assertRaises(FileExistsError):
                write_private_result(path, receipt)

    def test_native_environment_is_unaligned_and_rejects_legacy_true_vocab(self):
        native_env = {
            "LUMENRL_ATOM_OP_ALIGNMENT": "0",
            "LUMEN_ATOM_MAIN_AITER_COMPAT": "0",
            "LUMEN_ATOM_NATIVE_MXFP4_GRAPH": "1",
        }
        with patch.dict(os.environ, native_env, clear=False):
            os.environ.pop("LUMENRL_ATOM_TRUE_VOCAB_SIZE", None)
            result = _check_actor_environment()
            self.assertEqual(result["LUMENRL_ATOM_OP_ALIGNMENT"], "0")
            self.assertEqual(result["LUMENRL_ATOM_TRUE_VOCAB_SIZE"], "unset")
        with patch.dict(os.environ, {**native_env, "LUMENRL_ATOM_OP_ALIGNMENT": "1"}, clear=False):
            with self.assertRaisesRegex(RuntimeError, "ALIGNMENT=0"):
                _check_actor_environment()
        with patch.dict(os.environ, native_env, clear=False):
            os.environ["LUMENRL_ATOM_TRUE_VOCAB_SIZE"] = "151669"
            with self.assertRaisesRegex(RuntimeError, "TRUE_VOCAB_SIZE to be unset"):
                _check_actor_environment()

    def test_actor_config_requires_final3_mxfp4_and_lm_head_exclusion(self):
        config = {
            "policy": {
                "training_backend": "fsdp2",
                "generation": {
                    "atom_cfg": {
                        "online_quant_config": {"global_quant_config": "mxfp4_2d", "exclude_layer": ["lm_head"]}
                    }
                },
            },
            "quantization": {
                "training": {"mxfp4": True, "mxfp4_exclude_layers": ["lm_head"]},
                "rollout": {"precision": "mxfp4"},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp)
            (model_path / "config.json").write_text("{}\n")
            _resolved, model_config_hash = _validate_actor_config(config, model_path)
            self.assertEqual(len(model_config_hash), 64)
            config["policy"]["generation"]["atom_cfg"]["online_quant_config"]["exclude_layer"] = []
            with self.assertRaisesRegex(ValueError, "serving config"):
                _validate_actor_config(config, model_path)


if __name__ == "__main__":
    unittest.main()
