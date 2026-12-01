from __future__ import annotations

import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import atom_teacher_forced_b1 as b1


def _sha_ids(values):
    return hashlib.sha256(b"".join(struct.pack("<I", value) for value in values)).hexdigest()


def _config(root: Path):
    serving = {
        "effective_engine_config": {"true_vocab_size": 0},
        "cudagraph_capture_sizes": list(range(1, 65)),
        "attention": "native",
        "environment": {
            "LUMENRL_ATOM_OP_ALIGNMENT": "0",
            "LUMEN_ATOM_MAIN_AITER_COMPAT": "0",
            "LUMEN_ATOM_NATIVE_MXFP4_GRAPH": "1",
            "LUMEN_ATOM_MXFP4_2D": "1",
            "ATOM_FORCE_ATTN_TRITON": "0",
            "ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM": "1",
            "LUMEN_FAST_QUANT_DISPATCH": "1",
        },
    }
    prompt = [7, 13, 99]
    response = [42, 43, 2]
    checkpoint_manifest = {
        "artifacts": {"config.json": "b" * 64},
        "shards": {"model.safetensors-00001": "e" * 64},
    }
    checkpoint_hash = b1.canonical_json_sha256(checkpoint_manifest)
    runtime_manifest = {"image": "sha256:fixture", "source_hashes": {"atom": "f" * 64}}
    tokenizer_files = {"tokenizer.json": "a" * 64}
    return {
        "schema": "mx-logprob-triad-schedule-v1",
        "run_id": "triad-contract",
        "scratch_root": str(root.resolve()),
        "arm": "mxfp4_native",
        "prompt_token_ids": prompt,
        "response_token_ids": response,
        "prompt_token_ids_sha256": _sha_ids(prompt),
        "response_token_ids_sha256": _sha_ids(response),
        "attention_mask": [1] * (len(prompt) + len(response)),
        "temperature": 1.0,
        "top_k": -1,
        "top_p": 1.0,
        "max_new_tokens": 256,
        "eos_token_id": 2,
        "identity": {
            "checkpoint_identity_sha256": checkpoint_hash,
            "model_config_sha256": "b" * 64,
            "runtime_identity_sha256": b1.canonical_json_sha256(runtime_manifest),
            "tokenizer_identity_sha256": b1.canonical_json_sha256(tokenizer_files),
        },
        "checkpoint_manifest": checkpoint_manifest,
        "runtime_identity_manifest": runtime_manifest,
        "tokenizer_files_sha256": tokenizer_files,
        "serving_config": serving,
        "serving_config_sha256": hashlib.sha256(
            json.dumps(serving, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
        ).hexdigest(),
        "serving_config_semantic_sha256": hashlib.sha256(
            json.dumps(
                {key: value for key, value in serving.items() if key != "effective_engine_config_raw"},
                sort_keys=True, separators=(",", ":"), ensure_ascii=True,
            ).encode()
        ).hexdigest(),
        "serving_graph_size": 64,
    }


class BatchOneScheduleContracts(unittest.TestCase):
    def test_accepts_private_real_schedule_with_eos_and_native_graph_recipe(self):
        with tempfile.TemporaryDirectory() as temp:
            parsed = b1.validate_schedule(_config(Path(temp)))
            self.assertEqual(parsed["prompt_token_ids"], [7, 13, 99])
            self.assertEqual(parsed["response_token_ids"], [42, 43, 2])
            self.assertEqual(parsed["arm"], "mxfp4_native")
            self.assertEqual(parsed["serving_graph_size"], 64)

    def test_full_and_semantic_serving_hashes_have_distinct_contracts(self):
        with tempfile.TemporaryDirectory() as temp:
            config = _config(Path(temp))
            config["serving_config"]["effective_engine_config_raw"] = {
                "port": 43125, "quant_config": "<atom.config.QuantizationConfig object at 0xabc>"
            }
            config["serving_config_sha256"] = b1.canonical_json_sha256(config["serving_config"])
            semantic = {
                key: value for key, value in config["serving_config"].items()
                if key != "effective_engine_config_raw"
            }
            config["serving_config_semantic_sha256"] = b1.canonical_json_sha256(semantic)
            b1.validate_schedule(config)

            tampered_raw = _config(Path(temp))
            tampered_raw["serving_config"]["effective_engine_config_raw"] = {"port": 43126}
            with self.assertRaisesRegex(ValueError, "canonical JSON hash"):
                b1.validate_schedule(tampered_raw)

            tampered_semantic = _config(Path(temp))
            tampered_semantic["serving_config"]["attention"] = "changed"
            tampered_semantic["serving_config_sha256"] = b1.canonical_json_sha256(tampered_semantic["serving_config"])
            with self.assertRaisesRegex(ValueError, "semantic JSON hash"):
                b1.validate_schedule(tampered_semantic)

    def test_rejects_tampered_ids_or_wrong_sampling_contract(self):
        for field, value in (
            ("temperature", 0.0),
            ("top_k", 8),
            ("top_p", 0.9),
            ("arm", "mxfp4_c4"),
        ):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temp:
                config = _config(Path(temp))
                config[field] = value
                with self.assertRaises((ValueError, RuntimeError)):
                    b1.validate_schedule(config)

        with tempfile.TemporaryDirectory() as temp:
            config = _config(Path(temp))
            config["response_token_ids"] = [42, 2, 43]
            config["response_token_ids_sha256"] = _sha_ids(config["response_token_ids"])
            with self.assertRaisesRegex((ValueError, RuntimeError), "EOS"):
                b1.validate_schedule(config)

    def test_accepts_a_256_token_natural_length_cap_without_eos(self):
        with tempfile.TemporaryDirectory() as temp:
            config = _config(Path(temp))
            config["response_token_ids"] = [42] * 256
            config["response_token_ids_sha256"] = _sha_ids(config["response_token_ids"])
            config["attention_mask"] = [1] * (len(config["prompt_token_ids"]) + 256)
            parsed = b1.validate_schedule(config)
            self.assertEqual(len(parsed["response_token_ids"]), 256)

    def test_refuses_existing_raw_outputs_and_confines_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            config = b1.validate_schedule(_config(Path(temp)))
            outputs = b1.prepare_private_outputs(config)
            self.assertTrue(outputs.logits_path.parent.is_dir())
            outputs.logits_path.write_bytes(b"preserve")
            with self.assertRaises(FileExistsError):
                b1.prepare_private_outputs(config)

    def test_verifies_single_prefill_then_teacher_forced_decode_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            state = b1.BatchOneRunState(
                b1.validate_schedule(_config(Path(temp))),
                topology={"tensor_parallel_size": 1, "pipeline_parallel_size": 1},
                is_writer=False,
            )
            state.verify_inputs([7, 13, 99], SimpleNamespace(), SimpleNamespace(
                scheduled_tokens=3, scheduled_bs=1, running_bs=1, positions=[0, 1, 2],
                is_prefill=True, forward_mode=SimpleNamespace(use_cudagraph=False),
            ))
            state.verify_inputs([42], SimpleNamespace(), SimpleNamespace(
                scheduled_tokens=1, scheduled_bs=1, running_bs=1, positions=[3],
                is_prefill=False, forward_mode=SimpleNamespace(use_cudagraph=True),
            ))
            self.assertEqual(state.decode_forwards, 1)
            self.assertTrue(state.metadata[-1]["used_graph"])

    def test_reqgraph_receipt_records_positive_segments_for_batch_one_key(self):
        class Segments:
            num_segments = 3

        class ReqGraph:
            def __init__(self):
                self._buckets = {}

            def key(self, args, kwargs):
                return (1, 0)

            def record(self, forward, args=(), kwargs=None, key=None, phase=None):
                actual = self.key(args, kwargs or {}) if key is None else key
                self._buckets[(phase, actual)] = (Segments(), (), {})
                return forward(*args, **(kwargs or {}))

            def replay(self, args=(), kwargs=None, key=None, phase=None):
                return "replayed"

        atom = SimpleNamespace(__path__=[])
        utils = SimpleNamespace(__path__=[])
        forward_context = SimpleNamespace(request_bucket=lambda batch, query: (1, 0))
        modules = {
            "atom": atom,
            "atom.utils": utils,
            "atom.utils.forward_context": forward_context,
        }
        with tempfile.TemporaryDirectory() as temp, mock.patch.dict(sys.modules, modules):
            module = SimpleNamespace(ReqGraph=ReqGraph)
            self.assertTrue(b1.install_req_graph_observer(
                module, receipt_dir=temp, run_id="triad-contract", serving_graph_size=64,
            ))
            graph = ReqGraph()
            self.assertEqual(graph.record(lambda: "recorded", key=(1, 0)), "recorded")
            self.assertEqual(graph.replay(key=(1, 0)), "replayed")
            rows = b1.read_graph_receipts(temp, run_id="triad-contract")
            self.assertEqual([row["event"] for row in rows], ["graph_record_success", "graph_replay_success"])
            self.assertEqual([row["segments"] for row in rows], [3, 3])
            self.assertTrue(all(row["graph_class"].endswith("ReqGraph") for row in rows))


if __name__ == "__main__":
    unittest.main()
