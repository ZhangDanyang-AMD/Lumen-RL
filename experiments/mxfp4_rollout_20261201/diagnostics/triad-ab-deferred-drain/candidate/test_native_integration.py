from __future__ import annotations

import contextlib
import os
import unittest
from types import SimpleNamespace

from native_caller import EXPECTED_KERNEL, NativeMxfp4Caller
from native_integration import (
    ENABLE_ENV,
    install_native_mxfp4_worker,
    install_native_quant_callsite,
    install_worker_dispatch_receipt,
    native_expected_refit_target_count,
)


class FakeTensor:
    def __init__(self, shape, *, dtype="u8", device="cuda:0", ptr=100):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self._ptr = ptr

    def data_ptr(self):
        return self._ptr

    def stride(self):
        step = 1
        result = []
        for size in reversed(self.shape):
            result.append(step)
            step *= size
        return tuple(reversed(result))

    def is_contiguous(self):
        return True

    def view(self, dtype):
        return FakeTensor(self.shape, dtype=dtype, device=self.device, ptr=self._ptr)

    def copy_(self, other):
        return self

    def contiguous(self):
        return self

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return FakeTensor(shape, dtype=self.dtype, device=self.device, ptr=self._ptr)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            first = key[0]
        else:
            first = key
        if isinstance(first, slice):
            length = len(range(*first.indices(self.shape[0])))
        else:
            length = 1
        return FakeTensor((length, *self.shape[1:]), dtype=self.dtype,
                          device=self.device, ptr=self._ptr)

    @property
    def data(self):
        return self


class FakeTorch:
    uint8 = "u8"
    bfloat16 = "bf16"

    class cuda:
        @staticmethod
        def is_current_stream_capturing():
            return False

    @staticmethod
    def zeros(shape, *, dtype, device):
        return FakeTensor(shape, dtype=dtype, device=device, ptr=500)

    @staticmethod
    def empty(shape, *, dtype, device):
        return FakeTensor(shape, dtype=dtype, device=device, ptr=600)


@contextlib.contextmanager
def enabled_env():
    previous = os.environ.get(ENABLE_ENV)
    os.environ[ENABLE_ENV] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(ENABLE_ENV, None)
        else:
            os.environ[ENABLE_ENV] = previous


class NativeIntegrationTests(unittest.TestCase):
    def _caller(self):
        asm_calls = []
        caller = NativeMxfp4Caller(
            enabled=True,
            torch=FakeTorch(),
            gemm_a4w4_asm=lambda *args, **kwargs: asm_calls.append((args, kwargs)),
            shuffle_weight=lambda tensor, **kwargs: FakeTensor(
                tensor.shape, dtype=tensor.dtype, device=tensor.device, ptr=700
            ),
            shuffle_scale_gemm=lambda tensor, **kwargs: FakeTensor(
                tensor.shape, dtype=tensor.dtype, device=tensor.device, ptr=800
            ),
            get_gemm_config=lambda *args: {
                "kernelName": EXPECTED_KERNEL,
                "splitK": 0,
            },
            device_fence=lambda: None,
        )
        layer = SimpleNamespace(
            prefix="model.qkv_proj",
            weight=FakeTensor((6144, 2048), ptr=1000),
            weight_scale=FakeTensor((6144, 128), ptr=2000),
            output_size=6144,
            mxfp4_2d=True,
            _mxfp4_2d_shape=(6144, 4096),
            _native_mxfp4_caller=caller,
            _native_mxfp4_projection="qkv_proj",
        )
        self.assertTrue(caller.register_layer(layer.prefix, "qkv_proj", layer))
        return caller, layer, asm_calls

    def test_default_off_leaves_native_quant_callsite_untouched(self):
        original = lambda *args: "native-plain"
        quant_main = SimpleNamespace(
            __file__=__file__, _gemm_2d=original,
        )
        self.assertFalse(install_native_quant_callsite(quant_main))
        self.assertIs(quant_main._gemm_2d, original)

    def test_registered_exact_shape_uses_asm_after_native_activation_quant(self):
        caller, layer, asm_calls = self._caller()
        quant_calls = []
        plain_calls = []

        def quantize(x):
            quant_calls.append(x)
            rows = x.shape[-2]
            return (
                FakeTensor((rows, 2048), ptr=3000),
                FakeTensor((rows, 128), ptr=4000),
            )

        quant_main = SimpleNamespace(
            __file__=os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "current-base-probability-outer-v1",
                             "native", "merged-atom-patch", "quant_main.py")
            ),
        )
        linear = SimpleNamespace(
            gemm_afp4wfp4=lambda *args, **kwargs: args[5],
            MXFP4_QUANT_BLOCK_SIZE=128,
        )
        def public_gemm(*args, **kwargs):
            plain_calls.append((args, kwargs))
            return args[5]

        linear.gemm_afp4wfp4 = public_gemm

        def native_gemm(linear_module, target, x, x_scale, otype):
            x_packed, activation_scale = quantize(x)
            rows = x_packed.shape[0]
            padded = (rows + linear_module.MXFP4_QUANT_BLOCK_SIZE - 1) // linear_module.MXFP4_QUANT_BLOCK_SIZE * linear_module.MXFP4_QUANT_BLOCK_SIZE
            output = FakeTensor((padded, target.output_size), dtype=otype)
            result = linear_module.gemm_afp4wfp4(
                x_packed.view("u8"), target.weight.view("u8"),
                activation_scale.view("u8"), target.weight_scale.view("u8"),
                otype, output,
            )
            return result[:rows, ...].reshape(*x.shape[:-1], target.output_size)

        quant_main._check_env = lambda: None
        quant_main.quantize_mxfp4_2d_activation = quantize
        quant_main._gemm_2d = native_gemm
        with enabled_env():
            self.assertTrue(install_native_quant_callsite(quant_main, linear_module=linear))
        x = FakeTensor((1, 32723, 4096), dtype="bf16", ptr=1500)
        result = quant_main._gemm_2d(linear, layer, x, None, "bf16")
        self.assertEqual(len(quant_calls), 1)
        self.assertEqual(len(asm_calls), 1)
        self.assertEqual(plain_calls, [])
        self.assertEqual(result.shape, (1, 32723, 6144))
        self.assertEqual(caller.snapshot()["counters"]["asm_hit"], 1)
        fallback = quant_main._gemm_2d(
            linear, layer, FakeTensor((1, 64, 4096), dtype="bf16", ptr=1600), None, "bf16"
        )
        self.assertEqual(fallback.shape, (1, 64, 6144))
        self.assertEqual(len(plain_calls), 1)
        self.assertEqual(caller.snapshot()["counters"]["plain_shape"], 1)

    def test_refit_receipt_count_must_match_pinned_inventory(self):
        worker = SimpleNamespace(
            get_lumen_refit_receipt=lambda expect_committed=False: {
                "mxfp4_2d_target_count": 143,
            }
        )
        with self.assertRaisesRegex(RuntimeError, "expected 144"):
            native_expected_refit_target_count(worker, expected_count=144)

    def test_worker_install_refuses_unmatched_full_inventory_before_patching(self):
        worker = SimpleNamespace(
            world_size=1,
            _get_param_to_module_mapping=lambda: {},
        )
        quant_main = SimpleNamespace(__file__=__file__, _gemm_2d=lambda *args: None)
        original = quant_main._gemm_2d
        with enabled_env(), self.assertRaisesRegex(RuntimeError, "inventory drift"):
            install_native_mxfp4_worker(
                worker,
                object,
                quant_main,
                (),
            )
        self.assertIs(quant_main._gemm_2d, original)

    def test_matching_startup_receipt_returns_pinned_target_count(self):
        worker = SimpleNamespace(
            get_lumen_refit_receipt=lambda expect_committed=False: {
                "mxfp4_2d_target_count": 144,
            }
        )
        self.assertEqual(native_expected_refit_target_count(worker), 144)

    def test_worker_receipt_includes_only_bounded_dispatch_snapshot(self):
        class FakeWorker:
            def get_lumen_refit_receipt(self, expect_committed=True):
                return {"refit_generation": 4, "mxfp4_2d_target_count": 144}

        worker = FakeWorker()
        worker.caller = SimpleNamespace(
            enabled=True,
            snapshot=lambda: {
                "enabled": True,
                "generation": 4,
                "counters": {"asm_hit": 2, "plain_shape": 5},
            }
        )
        self.assertTrue(install_worker_dispatch_receipt(FakeWorker, lambda item: item.caller))
        receipt = worker.get_lumen_refit_receipt()
        self.assertEqual(receipt["refit_generation"], 4)
        self.assertEqual(
            receipt["native_mxfp4_caller"],
            {"enabled": True, "generation": 4,
             "counters": {"asm_hit": 2, "plain_shape": 5}},
        )


if __name__ == "__main__":
    unittest.main()
