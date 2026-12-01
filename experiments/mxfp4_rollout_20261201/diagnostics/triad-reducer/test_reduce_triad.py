from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import reduce_triad as reducer


def _ids_hash(values):
    return hashlib.sha256(b"".join(struct.pack("<I", value) for value in values)).hexdigest()


def _write_npy(path: Path, rows, dtype="<f4"):
    shape = (len(rows), len(rows[0]))
    header = repr({"descr": dtype, "fortran_order": False, "shape": shape})
    header = header[:-1] + ", }"  # canonical NPY dictionary spelling
    header_bytes = header.encode("latin1")
    padding = (16 - ((10 + len(header_bytes) + 1) % 16)) % 16
    header_bytes += b" " * padding + b"\n"
    with path.open("wb") as stream:
        stream.write(b"\x93NUMPY\x01\x00")
        stream.write(struct.pack("<H", len(header_bytes)))
        stream.write(header_bytes)
        code = "<f" if dtype in ("<f4", "=f4") else "<d"
        for row in rows:
            for value in row:
                stream.write(struct.pack(code, float(value)))


def _fixture(root: Path):
    prompt, response, mask, eos = [1, 2], [3, 5], [1, 1, 1, 1], 5
    identity = {
        "checkpoint_identity_sha256": "a" * 64,
        "model_config_sha256": "b" * 64,
        "runtime_identity_sha256": "c" * 64,
        "tokenizer_identity_sha256": "d" * 64,
    }
    checkpoint = {"artifacts": {"config.json": "b" * 64}, "shards": {"model.safetensors": "e" * 64}}
    runtime = {"image": "sha256:test", "source_hashes": {"atom": "f" * 64}}
    tokenizer = {"tokenizer.json": "1" * 64}
    identity["checkpoint_identity_sha256"] = reducer.canonical_sha256(checkpoint)
    identity["runtime_identity_sha256"] = reducer.canonical_sha256(runtime)
    identity["tokenizer_identity_sha256"] = reducer.canonical_sha256(tokenizer)
    serving = {
        "effective_engine_config": {
            "tensor_parallel_size": 1,
            "true_vocab_size": 0,
            "online_quant_config": {"global_quant_config": "mxfp4_2d", "exclude_layer": ["lm_head"]},
        },
        "graph": {"cudagraph_capture_sizes": list(range(1, 65))},
    }
    a = {
        "schema": reducer.SCHEDULE_SCHEMA,
        "run_id": "triad-fixture",
        "arm": "mxfp4_native",
        "prompt_token_ids": prompt,
        "response_token_ids": response,
        "prompt_token_ids_sha256": _ids_hash(prompt),
        "response_token_ids_sha256": _ids_hash(response),
        "attention_mask": mask,
        "temperature": 1.0,
        "top_k": -1,
        "top_p": 1.0,
        "max_new_tokens": 256,
        "eos_token_id": eos,
        "identity": identity,
        "checkpoint_manifest": checkpoint,
        "runtime_identity_manifest": runtime,
        "tokenizer_files_sha256": tokenizer,
        "tokenizer_asset_manifest_schema": "hf-tokenizer-assets-v1",
        "serving_config": serving,
        "serving_config_sha256": reducer.canonical_sha256(serving),
        "serving_config_semantic_sha256": reducer.canonical_sha256(serving),
        "serving_graph_size": 64,
        "generation_logprobs": [-0.5, -1.25],
        "stop_reason": "eos",
    }
    response_positions = [1, 2]
    logit_rows = [[0.0, 0.5, 1.0, 1.5, -0.25, 0.75, 0.25, -1.0], [0.1, -0.3, 0.2, 1.2, -0.4, 1.7, 0.9, -0.5]]
    logits_path = root / "b.sampler-input-logits.npy"
    _write_npy(logits_path, logit_rows)
    b = {
        "schema": reducer.B_RECEIPT_SCHEMA,
        "status": "complete",
        "run_id": a["run_id"],
        "arm": "mxfp4_native",
        "sampling": {"temperature": 1.0, "top_k": -1, "top_p": 1.0, "max_new_tokens": 256},
        "identity": identity,
        "checkpoint_manifest": checkpoint,
        "runtime_identity_manifest": runtime,
        "tokenizer_files_sha256": tokenizer,
        "prompt_token_ids_sha256": a["prompt_token_ids_sha256"],
        "response_token_ids_sha256": a["response_token_ids_sha256"],
        "attention_mask_sha256": hashlib.sha256(bytes(mask)).hexdigest(),
        "serving_config_sha256": a["serving_config_sha256"],
        "logits_semantics": "RLHFModelRunner postprocess sampler-input logits after any configured true-vocabulary masking",
        "actual_logit_support_width": 8,
        "logit_shape": [2, 8],
        "sample_steps": 2,
        "returned_response_token_count": 2,
        "returned_response_token_ids_sha256": a["response_token_ids_sha256"],
        "eos_token_id_sha256": _ids_hash([eos]),
        "sampler_support": {
            "width_by_forward": [8, 8],
            "finite_count_by_forward": [8, 8],
            "contiguous_prefix_by_forward": [True, True],
        },
        "logits_file": logits_path.name,
        "logits_sha256": reducer.sha256_file(logits_path),
        "per_forward": [
            {
                "sample_step": 0,
                "target_token_id_sha256": _ids_hash([response[0]]),
                "is_prefill": True,
                "input_ids_sha256": a["prompt_token_ids_sha256"],
                "scheduled_tokens": 2,
                "position_first": 0,
                "position_last": 1,
            },
            {
                "sample_step": 1,
                "target_token_id_sha256": _ids_hash([response[1]]),
                "is_prefill": False,
                "input_ids_sha256": _ids_hash([response[0]]),
                "scheduled_tokens": 1,
                "position_first": 2,
                "position_last": 2,
            },
        ],
    }
    input_bytes = b"".join(struct.pack("<q", value) for value in prompt + response)
    pos_bytes = b"".join(struct.pack("<q", value) for value in range(4))
    model_input = {
        "input_ids_sha256": hashlib.sha256(input_bytes).hexdigest(),
        "input_ids_shape": [1, 4],
        "input_ids_dtype": "torch.int64",
        "position_ids_sha256": hashlib.sha256(pos_bytes).hexdigest(),
        "position_ids_shape": [1, 4],
    }
    model_input["sha256"] = reducer.canonical_sha256(model_input)
    c_values = [-0.55, -1.15]
    c = {
        "schema": reducer.C_RECEIPT_SCHEMA,
        "status": "private_actor_forward_complete",
        "run_id": a["run_id"],
        "arm": "mxfp4_native",
        "precision": "mxfp4",
        "identity": identity,
        "checkpoint_manifest": checkpoint,
        "runtime_identity_manifest": runtime,
        "tokenizer_files_sha256": tokenizer,
        "verified_tokenizer_identity": {
            "status": "schedule_identity_bound", "matcher": "hf-tokenizer-assets-v1",
            "sha256": identity["tokenizer_identity_sha256"], "files_sha256": tokenizer, "asset_count": len(tokenizer),
        },
        "prompt_token_ids_sha256": a["prompt_token_ids_sha256"],
        "response_token_ids_sha256": a["response_token_ids_sha256"],
        "attention_mask_sha256": b["attention_mask_sha256"],
        "schedule_sha256": reducer.canonical_sha256(a),
        "serving_config_sha256": a["serving_config_sha256"],
        "response_token_count": 2,
        "sequence_width": 4,
        "response_logprob_positions": response_positions,
        "optimizer_step_applied": False,
        "train_step_called": False,
        "optimizer_step_called": False,
        "actor_alignment_mode": "LUMENRL_ATOM_OP_ALIGNMENT=0; LUMENRL_ATOM_TRUE_VOCAB_SIZE unset",
        "live_precision_inventory": {
            "status": "verified",
            "precision": "mxfp4_dynamic_from_fp32_or_bf16_actor_master",
            "target_count": 7,
            "layer_count": 1,
            "mxfp4_marker_count": 7,
            "activation_quantizer_marker_count": 7,
            "packed_weight_count": 0,
            "lm_head": {"mxfp4_marked": False},
        },
        "actor_compute_precision_receipt": {"status": "verified", "dtype": "torch.bfloat16", "target_count": 7, "lm_head_count": 1},
        "public_aiter_mxfp4_gemm_dispatch": {
            "counts": {"attempts": 1, "returns": 1, "exceptions": 0},
            "actual_operand_receipt": {
                "calls": 1,
                "operand_signatures": [{
                    "dtypes": ["torch.uint8"] * 4,
                    "shapes": [[4, 16], [32, 16], [4, 1], [32, 1]],
                    "element_sizes": [1, 1, 1, 1],
                }],
            },
        },
        "actual_model_input": model_input,
        "actual_model_output": {
            "sha256": "2" * 64, "shape": [1, 3], "dtype": "torch.float32",
            "scope": "complete shifted log_probs returned by LumenActorWorker.compute_log_probs",
        },
        "private_response_log_probs": c_values,
        "private_response_log_probs_sha256_f32le": hashlib.sha256(b"".join(struct.pack("<f", v) for v in c_values)).hexdigest(),
    }
    hashes = {name: hashlib.sha256(name.encode()).hexdigest() for name in ("a_schedule", "b_receipt", "b_logits", "c_receipt")}
    return a, b, logits_path, c, hashes


class ReducerContracts(unittest.TestCase):
    def test_valid_triplet_exports_aggregates_only(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b, logits, c, hashes = _fixture(Path(temp))
            result = reducer.reduce_triad(a, b, logits, c, artifact_hashes=hashes)
            self.assertEqual(set(result["comparisons"]), {"A-B", "B-C", "A-C"})
            self.assertEqual(result["response_token_count"], 2)
            self.assertEqual(result["comparisons"]["A-B"]["token_count"], 2)
            self.assertNotIn("private_response_log_probs", result)
            self.assertNotIn("prompt_token_ids", result)
            self.assertNotIn("generation_logprobs", result)

    def test_rejects_identity_or_position_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b, logits, c, hashes = _fixture(Path(temp))
            bad = copy.deepcopy(c)
            bad["identity"]["runtime_identity_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "identities differ"):
                reducer.reduce_triad(a, b, logits, bad, artifact_hashes=hashes)
            bad = copy.deepcopy(c)
            bad["response_logprob_positions"] = [0, 1]
            with self.assertRaisesRegex(ValueError, "positions"):
                reducer.reduce_triad(a, b, logits, bad, artifact_hashes=hashes)

    def test_rejects_bad_logits_shape_or_wrong_response_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            a, b, logits, c, hashes = _fixture(root)
            b["per_forward"][0]["target_token_id_sha256"] = _ids_hash([a["response_token_ids"][1]])
            with self.assertRaisesRegex(ValueError, "target order"):
                reducer.reduce_triad(a, b, logits, c, artifact_hashes=hashes)

            a, b, logits, c, hashes = _fixture(root)
            wrong_dtype = root / "wrong.npy"
            _write_npy(wrong_dtype, [[0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8]], dtype="<f8")
            b["logits_file"] = wrong_dtype.name
            b["logits_sha256"] = reducer.sha256_file(wrong_dtype)
            with self.assertRaisesRegex(ValueError, "dtype"):
                reducer.reduce_triad(a, b, wrong_dtype, c, artifact_hashes=hashes)


if __name__ == "__main__":
    unittest.main()
