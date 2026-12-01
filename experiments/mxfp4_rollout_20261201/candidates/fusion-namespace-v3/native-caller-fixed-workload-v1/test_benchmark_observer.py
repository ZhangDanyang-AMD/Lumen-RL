import types
import unittest
import tempfile
from pathlib import Path

from benchmark_observer import WorkerDispatchRecorder


class FakeEvent:
    def __init__(self, **_kwargs):
        self.recorded = 0

    def record(self):
        self.recorded += 1

    def elapsed_time(self, other):
        if self.recorded != 1 or other.recorded != 1:
            raise AssertionError("CUDA events must be recorded exactly once")
        return 0.75


class FakeCaller:
    def __init__(self, strategy):
        self.strategy = strategy

    def snapshot(self):
        return {
            "generation": 1,
            "last_dispatch_by_registered_layer": {
                "model.layers.0.self_attn.qkv_proj": {
                    "strategy": self.strategy,
                    "kernel_name": "kernel",
                }
            },
        }


class BenchmarkObserverTests(unittest.TestCase):
    def test_quant_wrapper_records_one_call_without_running_comparison_gemm(self):
        calls = []

        def gemm_2d(linear, layer, x, x_scale, otype):
            calls.append((linear, layer, x, x_scale, otype))
            if x.shape[0] == 2:
                worker._native_mxfp4_caller_v1.strategy = "plain"
            return "output"

        module = types.SimpleNamespace(_gemm_2d=gemm_2d)
        worker = types.SimpleNamespace(_native_mxfp4_caller_v1=FakeCaller("asm"))
        torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                Event=FakeEvent,
                synchronize=lambda: None,
                is_current_stream_capturing=lambda: False,
            )
        )
        with tempfile.TemporaryDirectory() as temp:
            phase_file = Path(temp) / "phase.txt"
            phase_file.write_text("prefill_warmup\n", encoding="utf-8")
            recorder = WorkerDispatchRecorder(torch, worker, phase_file=phase_file)
            recorder.wrap_quant_main(module)

            layer = types.SimpleNamespace(
                mxfp4_2d=True,
                prefix="model.layers.0.self_attn.qkv_proj",
                output_size=6144,
            )
            x = types.SimpleNamespace(shape=(32768, 4096), numel=lambda: 32768 * 4096)
            result = module._gemm_2d("linear", layer, x, None, "bf16")
            x2 = types.SimpleNamespace(shape=(2, 4096), numel=lambda: 2 * 4096)
            module._gemm_2d("linear", layer, x2, None, "bf16")
            snapshot = recorder.snapshot()

        self.assertEqual(result, "output")
        self.assertEqual(len(calls), 2)
        self.assertEqual(snapshot["selected_call_count"], 2)
        row = next(item for item in snapshot["samples"] if item["m"] == 32768)
        self.assertEqual(row["m"], 32768)
        self.assertEqual(row["n"], 6144)
        self.assertEqual(row["k"], 4096)
        self.assertEqual(row["dispatch_strategy"], "asm")
        self.assertEqual(row["generation"], 1)
        self.assertEqual(row["phase"], "prefill_warmup")
        self.assertEqual(row["cuda_event_ms"], 0.75)
        tail = next(item for item in snapshot["samples"] if item["m"] == 2)
        self.assertEqual(tail["request_index"], 0)
        self.assertEqual(tail["component"], "decode_tail")
        self.assertEqual(tail["dispatch_strategy"], "plain")

    def test_plain_baseline_records_without_candidate_caller(self):
        module = types.SimpleNamespace(_gemm_2d=lambda *_args: "plain")
        worker = types.SimpleNamespace()
        torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                Event=FakeEvent,
                synchronize=lambda: None,
                is_current_stream_capturing=lambda: False,
            )
        )
        with tempfile.TemporaryDirectory() as temp:
            phase_file = Path(temp) / "phase.txt"
            phase_file.write_text("prefill_warmup\n", encoding="utf-8")
            recorder = WorkerDispatchRecorder(torch, worker, phase_file=phase_file)
            recorder.wrap_quant_main(module)
            layer = types.SimpleNamespace(
                mxfp4_2d=True,
                prefix="model.layers.0.self_attn.o_proj",
                output_size=4096,
            )
            x = types.SimpleNamespace(shape=(32768, 4096), numel=lambda: 32768 * 4096)

            module._gemm_2d(None, layer, x, None, "bf16")
            row = recorder.snapshot()["samples"][0]
        self.assertEqual(row["dispatch_strategy"], "plain")
        self.assertIsNone(row["generation"])

    def test_startup_and_capture_forwards_do_not_shift_public_request_indexes(self):
        module = types.SimpleNamespace(_gemm_2d=lambda *_args: "ok")
        worker = types.SimpleNamespace()
        torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                Event=FakeEvent,
                synchronize=lambda: None,
                is_current_stream_capturing=lambda: False,
            )
        )
        with tempfile.TemporaryDirectory() as temp:
            phase_file = Path(temp) / "phase.txt"
            recorder = WorkerDispatchRecorder(torch, worker, phase_file=phase_file)
            recorder.wrap_quant_main(module)
            names = [
                (f"model.layers.{layer}.self_attn.{projection}", 6144 if projection == "qkv_proj" else 4096)
                for layer in range(36)
                for projection in ("qkv_proj", "o_proj")
            ]

            def forward(phase, m):
                phase_file.write_text(phase + "\n", encoding="utf-8")
                for name, output_size in names:
                    layer = types.SimpleNamespace(mxfp4_2d=True, prefix=name, output_size=output_size)
                    x = types.SimpleNamespace(shape=(m, 4096), numel=lambda m=m: m * 4096)
                    module._gemm_2d(None, layer, x, None, "bf16")

            forward("engine_startup", 32768)
            forward("reqgraph_capture", 1)
            forward("prefill_warmup", 32768)
            forward("prefill_timed_0", 32768)
            snapshot = recorder.snapshot()

        self.assertEqual(len(snapshot["samples"]), 144)
        self.assertEqual({row["request_index"] for row in snapshot["samples"]}, {0, 1})
        self.assertEqual(
            {row["phase"] for row in snapshot["samples"]},
            {"prefill_warmup", "prefill_timed_0"},
        )


if __name__ == "__main__":
    unittest.main()
