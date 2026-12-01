from __future__ import annotations

import ast
import copy
import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(os.environ.get(
    "TRIAD_MODEL_RUNNER_SOURCE",
    ROOT / "outputs" / "atom-public-sampling-source-v1" / "model_engine" / "model_runner.py",
)).resolve()
PINNED_MODEL_RUNNER_SHA256 = "e90102f131bf9b163b33c2cb39fcc478c88bf8d40a063474e86af0a8b59bc07f"
DELTA_ROOT = ROOT / "work" / "mx-triad-deployment-v1" / "ab-derived-a-graph-observer-fix-r5-ready2-deferred-drain-v1"
ADAPTER_ROOT = DELTA_ROOT / "mx-triad-atom-v1"
REDUCER_ROOT = ROOT / "work" / "mx-triad-reducer-v1"
sys.path.insert(0, str(ADAPTER_ROOT))
sys.path.insert(0, str(REDUCER_ROOT))
import atom_teacher_forced_b1 as b1  # noqa: E402
import reduce_triad as triad_reducer  # noqa: E402
import test_reduce_triad as reducer_fixtures  # noqa: E402
from test_atom_teacher_forced_b1 import _config, _sha_ids  # noqa: E402


def _pinned_prepare_sampled_ids():
    raw = SOURCE.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != PINNED_MODEL_RUNNER_SHA256:
        raise AssertionError(f"pinned ModelRunner source changed: {digest}")
    tree = ast.parse(raw, filename=str(SOURCE))
    owner = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "tokenIDProcessor"
    )
    method = next(
        node for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name == "prepare_sampled_ids"
    )
    extracted = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0,
            ),
            ast.ClassDef(
                name="PinnedTokenIDProcessor",
                bases=[],
                keywords=[],
                body=[copy.deepcopy(method)],
                decorator_list=[],
            ),
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(extracted)
    namespace: dict[str, object] = {}
    exec(compile(extracted, str(SOURCE), "exec"), namespace)
    return namespace["PinnedTokenIDProcessor"].prepare_sampled_ids


class _TokenIds:
    def __init__(self, values: list[int]):
        self.values = list(values)

    def tolist(self) -> list[int]:
        return list(self.values)


class _PinnedDeferredProcessor:
    """CPU boundary around the pinned method's asynchronous device copies."""

    is_deferred_out = True
    token_ids_cpu = object()

    def __init__(self):
        self.prev_batch = None
        self.prev_req_ids = None
        self.pending_token_ids: list[int] | None = None

    def recv_async_output(self, _buffer):
        return list(self.pending_token_ids or [])

    def recv_logprobs(self):
        return None

    def send_to_cpu_async(self, sampled_token_ids, _buffer, _event, gpu_logprobs=None):
        self.pending_token_ids = sampled_token_ids.tolist()


def _pinned_token_dict(method, processor, req_id: int, sampled_token: int):
    batch = SimpleNamespace(req_ids=[req_id])
    return method(processor, batch, _TokenIds([sampled_token]), object())[0]


def _pinned_step(method, processor, req_id: int, sampled_token: int):
    token_id_dict = _pinned_token_dict(method, processor, req_id, sampled_token)
    req_ids_out = [key for key in token_id_dict if key != -1]
    return SimpleNamespace(
        req_ids=req_ids_out,
        token_ids=[token_id_dict[key] for key in req_ids_out],
        is_deferred_out=bool(token_id_dict[-1]),
    )


def _make_state(
    root: Path, response: list[int], prompt: list[int] | None = None,
    eos_token_id: int | None = None,
):
    config = _config(root)
    if prompt is not None:
        config["prompt_token_ids"] = list(prompt)
        config["prompt_token_ids_sha256"] = _sha_ids(prompt)
    config["response_token_ids"] = list(response)
    config["response_token_ids_sha256"] = _sha_ids(response)
    if eos_token_id is not None:
        config["eos_token_id"] = eos_token_id
    config["attention_mask"] = [1] * (len(config["prompt_token_ids"]) + len(response))
    checked = b1.validate_schedule(config)
    state = b1.BatchOneRunState(
        checked,
        topology={"tensor_parallel_size": 1, "pipeline_parallel_size": 1},
        is_writer=False,
    )
    state.is_deferred_out = True
    return state


def _context(*, token_ids: list[int], positions: list[int], is_prefill: bool):
    return SimpleNamespace(
        scheduled_tokens=len(token_ids),
        scheduled_bs=1,
        running_bs=1,
        positions=positions,
        is_prefill=is_prefill,
        forward_mode=SimpleNamespace(use_cudagraph=not is_prefill),
    )


def _verify_prefill(state):
    prompt = state.prompt
    state.verify_inputs(
        prompt,
        SimpleNamespace(),
        _context(token_ids=prompt, positions=list(range(len(prompt))), is_prefill=True),
    )


def _verify_decode(state, token: int, decode_index: int):
    state.verify_inputs(
        [token],
        SimpleNamespace(),
        _context(
            token_ids=[token],
            positions=[len(state.prompt) + decode_index],
            is_prefill=False,
        ),
    )


def _mark_sampled_row(state):
    row = state.metadata[-1]
    sample_step = state.sampled_steps - 1
    row["sample_step"] = sample_step
    row["target_token_id_sha256"] = b1.token_ids_sha256([state.targets[sample_step]])


class PinnedDeferredOutputCharacterization(unittest.TestCase):
    def test_exact_model_runner_returns_prefill_sample_on_next_forward(self):
        method = _pinned_prepare_sampled_ids()
        processor = _PinnedDeferredProcessor()

        first = _pinned_token_dict(method, processor, req_id=17, sampled_token=42)
        self.assertEqual(first, {-1: 1})

        second = _pinned_token_dict(method, processor, req_id=17, sampled_token=43)
        self.assertEqual(second, {17: (42,), -1: 1})


class DeferredOutputAdapterRegression(unittest.TestCase):
    def test_single_token_schedule_requires_drain_to_return_prefill_sample(self):
        method = _pinned_prepare_sampled_ids()
        processor = _PinnedDeferredProcessor()
        with tempfile.TemporaryDirectory() as temp:
            state = _make_state(Path(temp), [2])
            _verify_prefill(state)

            state.sampled_steps += 1
            first = _pinned_step(method, processor, req_id=17, sampled_token=2)
            self.assertEqual(state.record_sampled_output(first), False)
            _mark_sampled_row(state)
            self.assertEqual(state.returned_steps, 0)
            with self.assertRaises(RuntimeError):
                state.complete()

            _verify_decode(state, 2, decode_index=0)
            drain = _pinned_step(method, processor, req_id=17, sampled_token=99)
            self.assertTrue(state.record_sampled_output(drain, final_drain=True))
            self.assertTrue(state.final_drain_seen)
            state.complete()
            self.assertEqual(state.actual_token_ids, [2])

    def test_three_tokens_are_returned_one_forward_late_then_drained(self):
        targets = [42, 43, 2]
        method = _pinned_prepare_sampled_ids()
        processor = _PinnedDeferredProcessor()
        with tempfile.TemporaryDirectory() as temp:
            state = _make_state(Path(temp), targets)
            _verify_prefill(state)

            for sample_index, target in enumerate(targets):
                if sample_index:
                    _verify_decode(state, targets[sample_index - 1], sample_index - 1)
                state.sampled_steps += 1
                returned = _pinned_step(method, processor, req_id=17, sampled_token=target)
                state.record_sampled_output(returned)
                _mark_sampled_row(state)

            self.assertEqual(state.sampled_steps, 3)
            self.assertEqual(state.returned_steps, 2)
            self.assertEqual(state.actual_token_ids, targets[:2])
            with self.assertRaises(RuntimeError):
                state.complete()

            _verify_decode(state, targets[-1], decode_index=2)
            drain = _pinned_step(method, processor, req_id=17, sampled_token=99)
            self.assertTrue(state.record_sampled_output(drain, final_drain=True))
            self.assertTrue(state.final_drain_seen)
            state.complete()
            self.assertEqual(state.actual_token_ids, targets)
            self.assertEqual(state.decode_forwards, 3)
            self.assertEqual(state.metadata[-1]["forward_kind"], "deferred_output_drain")
            self.assertTrue(state.metadata[-1]["deferred_output_drain_returned_token"])
            self.assertNotIn("sample_step", state.metadata[-1])

    def test_wrong_previous_token_is_rejected(self):
        method = _pinned_prepare_sampled_ids()
        processor = _PinnedDeferredProcessor()
        with tempfile.TemporaryDirectory() as temp:
            state = _make_state(Path(temp), [42, 43, 2])
            _verify_prefill(state)
            state.sampled_steps += 1
            first = _pinned_step(method, processor, req_id=17, sampled_token=999)
            self.assertFalse(state.record_sampled_output(first))

            _verify_decode(state, 42, decode_index=0)
            state.sampled_steps += 1
            wrong_return = _pinned_step(method, processor, req_id=17, sampled_token=43)
            with self.assertRaisesRegex(RuntimeError, "forced response token"):
                state.record_sampled_output(wrong_return)

    def test_empty_second_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            state = _make_state(Path(temp), [42, 43, 2])
            _verify_prefill(state)
            state.sampled_steps = 1
            self.assertFalse(state.record_sampled_output({"token_ids": []}))
            state.sampled_steps = 2
            with self.assertRaises(RuntimeError):
                state.record_sampled_output({"token_ids": []})

    def test_multi_token_postprocess_result_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            state = _make_state(Path(temp), [42, 43, 2])
            _verify_prefill(state)
            state.sampled_steps = 1
            with self.assertRaisesRegex(RuntimeError, "exactly one response token"):
                state.record_sampled_output({"token_ids": [(42, 43)]})

    def test_extra_final_drain_is_rejected(self):
        method = _pinned_prepare_sampled_ids()
        processor = _PinnedDeferredProcessor()
        with tempfile.TemporaryDirectory() as temp:
            state = _make_state(Path(temp), [2])
            _verify_prefill(state)
            state.sampled_steps = 1
            state.record_sampled_output(_pinned_step(method, processor, 17, 2))
            _mark_sampled_row(state)
            _verify_decode(state, 2, decode_index=0)
            state.record_sampled_output(
                _pinned_step(method, processor, 17, 99), final_drain=True,
            )
            state.complete()
            with self.assertRaises(RuntimeError):
                state.record_sampled_output({"token_ids": [99]}, final_drain=True)

    def test_sample_rows_and_separate_drain_are_consumed_by_real_reducer(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            a, b_receipt, logits_path, c, hashes = reducer_fixtures._fixture(root)
            prompt = a["prompt_token_ids"]
            response = a["response_token_ids"]
            state = _make_state(
                root, response, prompt=prompt, eos_token_id=a["eos_token_id"],
            )
            state.sampled_steps = len(response)
            state.returned_steps = len(response)
            state.actual_token_ids = list(response)
            state.prefill_forwards = 1
            state.decode_forwards = len(response)
            state.final_drain_seen = True
            state.metadata = [
                {
                    "forward_index": 0,
                    "forward_kind": "prefill",
                    "is_prefill": True,
                    "sample_step": 0,
                    "target_token_id_sha256": _sha_ids([response[0]]),
                    "input_ids_sha256": _sha_ids(prompt),
                    "scheduled_tokens": len(prompt),
                    "position_first": 0,
                    "position_last": len(prompt) - 1,
                },
                {
                    "forward_index": 1,
                    "forward_kind": "decode",
                    "is_prefill": False,
                    "sample_step": 1,
                    "target_token_id_sha256": _sha_ids([response[1]]),
                    "input_ids_sha256": _sha_ids([response[0]]),
                    "scheduled_tokens": 1,
                    "position_first": len(prompt),
                    "position_last": len(prompt),
                },
                {
                    "forward_index": 2,
                    "forward_kind": "deferred_output_drain",
                    "is_prefill": False,
                    "input_ids_sha256": _sha_ids([response[1]]),
                    "scheduled_tokens": 1,
                    "position_first": len(prompt) + 1,
                    "position_last": len(prompt) + 1,
                    "deferred_output_drain_returned_token": True,
                },
            ]

            sample_rows, drain_receipt = state._receipt_forward_sections()
            self.assertEqual([row["sample_step"] for row in sample_rows], [0, 1])
            self.assertEqual(drain_receipt["forward_count"], 1)
            self.assertTrue(drain_receipt["numeric_sample_steps_excluded"])
            b_receipt["per_forward"] = sample_rows
            b_receipt["deferred_output_drain"] = drain_receipt

            result = triad_reducer.reduce_triad(
                a, b_receipt, logits_path, c, artifact_hashes=hashes,
            )
            self.assertEqual(set(result["comparisons"]), {"A-B", "B-C", "A-C"})


if __name__ == "__main__":
    unittest.main()


