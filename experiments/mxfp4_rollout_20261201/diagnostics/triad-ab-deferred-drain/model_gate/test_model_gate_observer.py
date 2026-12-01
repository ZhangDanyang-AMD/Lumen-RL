from __future__ import annotations

import os
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import model_gate_observer as observer


class _FakeOutput:
    def __init__(self, shape, values=None):
        self.shape = shape
        self.dtype = "bf16"
        self.device = "cuda:0"
        self.values = list(values or [0.0])

    def numel(self):
        return len(self.values)

    def to(self, dtype=None):
        return self

    def __sub__(self, other):
        return _FakeDiff([left - right for left, right in zip(self.values, other.values)])


class _FakeScalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class _FakeDiff:
    def __init__(self, values):
        self.values = values

    def abs(self):
        return _FakeDiff([abs(value) for value in self.values])

    def max(self):
        return _FakeScalar(max(self.values))

    def square(self):
        return _FakeDiff([value * value for value in self.values])

    def sum(self):
        return _FakeScalar(sum(self.values))

    def to(self, dtype=None):
        return self


class _FakeFinite:
    def __init__(self, values):
        self.values = values

    def all(self):
        return self

    def item(self):
        return all(math.isfinite(value) for value in self.values)


class _FakeCuda:
    def __init__(self):
        self.synchronizations = 0

    def synchronize(self):
        self.synchronizations += 1


class _FakeTorch:
    float32 = "float32"
    float64 = "float64"

    def __init__(self):
        self.cuda = _FakeCuda()

    @staticmethod
    def is_tensor(value):
        return isinstance(value, _FakeOutput)

    @staticmethod
    def equal(left, right):
        return left.values == right.values

    @staticmethod
    def isfinite(value):
        return _FakeFinite(value.values)


class _FakeCaller:
    def __init__(self):
        self.torch = object()
        self._last_dispatch_by_registered_layer = {}
        self.dispatch_calls = 0
        self.dispatch = self._dispatch

    def _dispatch(self, **kwargs):
        self.dispatch_calls += 1
        name = kwargs["name"]
        n = 6144 if name.endswith("qkv_proj") else 4096
        self._last_dispatch_by_registered_layer[name] = {
            "strategy": "asm",
            "shape": [32768, n, 4096],
            "generation": 1,
        }
        return _FakeOutput((32768, n))

    def snapshot(self):
        return {"last_dispatch_by_registered_layer": dict(self._last_dispatch_by_registered_layer)}


class AsmPlainObserverTests(unittest.TestCase):
    def test_plain_path_runs_only_for_asm_during_the_m32768_prefill_phase(self):
        caller = _FakeCaller()
        plain_calls = []
        compare_result = {
            "exact_equal": True,
            "finite": True,
            "max_abs_diff": 0.0,
            "sum_squared_diff": 0.0,
            "output_elements": 32768 * 6144,
        }
        with tempfile.TemporaryDirectory() as directory:
            phase_file = Path(directory) / "phase.txt"
            with patch.dict(os.environ, {observer.PHASE_ENV: str(phase_file)}):
                observer._install_asm_plain_compare(caller)
                phase_file.write_text("post_refit\n", encoding="utf-8")
                caller.dispatch(
                    name="model.layers.0.self_attn.qkv_proj",
                    plain_call=lambda: plain_calls.append("unexpected"),
                )
                self.assertEqual(plain_calls, [])

                phase_file.write_text("m32768_prefill\n", encoding="utf-8")
                with patch.object(observer, "_compare_asm_plain_outputs", return_value=compare_result):
                    caller.dispatch(
                        name="model.layers.0.self_attn.qkv_proj",
                        plain_call=lambda: (plain_calls.append("plain") or _FakeOutput((32768, 6144))),
                    )

                receipt = observer._asm_plain_compare_receipt(caller)
        self.assertEqual(plain_calls, ["plain"])
        qkv = receipt["projections"]["qkv_proj"]
        self.assertEqual(qkv["asm_dispatch_calls"], 1)
        self.assertEqual(qkv["plain_calls"], 1)
        self.assertEqual(qkv["compared_calls"], 1)
        self.assertEqual(qkv["exact_equal_calls"], 1)
        self.assertEqual(qkv["finite_calls"], 1)
        self.assertEqual(qkv["unique_layers"], 1)

    def test_real_compare_helper_uses_exact_equality_and_reports_differences(self):
        torch = _FakeTorch()
        result = observer._compare_asm_plain_outputs(
            torch,
            _FakeOutput((1, 2), [1.0, 3.0]),
            _FakeOutput((1, 2), [1.0, 2.0]),
        )
        self.assertFalse(result["exact_equal"])
        self.assertTrue(result["finite"])
        self.assertEqual(result["max_abs_diff"], 1.0)
        self.assertEqual(result["sum_squared_diff"], 1.0)
        self.assertEqual(result["output_elements"], 2)
        self.assertGreaterEqual(torch.cuda.synchronizations, 2)

    def test_real_compare_helper_does_not_mark_nan_outputs_finite(self):
        result = observer._compare_asm_plain_outputs(
            _FakeTorch(),
            _FakeOutput((1, 1), [float("nan")]),
            _FakeOutput((1, 1), [float("nan")]),
        )
        self.assertFalse(result["exact_equal"])
        self.assertFalse(result["finite"])
        self.assertIsNone(result["max_abs_diff"])
        self.assertIsNone(result["sum_squared_diff"])


if __name__ == "__main__":
    unittest.main()
