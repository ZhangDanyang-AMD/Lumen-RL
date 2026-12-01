from __future__ import annotations

import hashlib
import inspect
import threading
import unittest
from types import SimpleNamespace

from native_caller import (
    EXPECTED_KERNEL,
    NativeMxfp4Caller,
    CallerUnavailable,
    install_worker_refit_hooks,
    _signature,
)


class FakeTensor:
    def __init__(self, shape, *, dtype="u8", device="cuda:0", ptr=100, version=0):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self._ptr = ptr
        self._version = version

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

    def copy_(self, other):
        return self

    def view(self, _dtype):
        return self

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return FakeTensor(shape, dtype=self.dtype, device=self.device, ptr=self._ptr)

    def contiguous(self):
        return self


class FakeTorch:
    uint8 = "u8"
    bfloat16 = "bf16"

    @staticmethod
    def zeros(shape, *, dtype, device):
        return FakeTensor(shape, dtype=dtype, device=device, ptr=500)

    @staticmethod
    def empty(shape, *, dtype, device):
        return FakeTensor(shape, dtype=dtype, device=device, ptr=600)


class FakeWeightUpdater:
    def __init__(self, caller, layer):
        self.caller = caller
        self.weight = layer.weight
        self.scale = layer.weight_scale
        self.next_generation = 1
        self.committed_generation = 0
        self.expected_target_count = 144
        self._completed_pair = set()

    def _copy_into_param(self, param, tensor):
        param._version += 1

    def update_weights_from_ipc(
        self, ipc_handle, bucket_meta, is_last=True, ipc_handles=None
    ):
        for key in bucket_meta:
            if key == "weight":
                self.weight._version += 1
                self._completed_pair.add(key)
            elif key == "scale":
                self.scale._version += 1
                self._completed_pair.add(key)
        if is_last and self._completed_pair == {"weight", "scale"}:
            self.committed_generation = self.next_generation
        return len(bucket_meta)

    def update_weights_from_shm(self, shm_name, bucket_meta, is_last=True):
        return self.update_weights_from_ipc(shm_name, bucket_meta, is_last)

    def update_weights(self, named_tensors, clear_kv_cache=True):
        self.weight._version += 1
        self.scale._version += 1
        self._completed_pair = {"weight", "scale"}
        self.committed_generation = self.next_generation
        return 2

    def get_lumen_refit_receipt(self, expect_committed=True):
        complete = self._completed_pair == {"weight", "scale"}
        return {
            "refit_installed": True,
            "refit_generation": self.committed_generation if complete else None,
            "mxfp4_2d_target_count": self.expected_target_count if complete else 0,
        }


class NativeCallerLifecycleTests(unittest.TestCase):
    def test_inference_tensor_version_property_does_not_break_storage_signature(self):
        class InferenceTensor(FakeTensor):
            def __init__(self, shape, *, ptr):
                self.shape = tuple(shape)
                self.dtype = "u8"
                self.device = "cuda:0"
                self._ptr = ptr

            @property
            def _version(self):
                raise RuntimeError("Inference tensors do not track version counter")

        tensor = InferenceTensor((16, 8), ptr=1234)
        signature = _signature(tensor)
        self.assertEqual(signature[:6], (id(tensor), 1234, (16, 8), (8, 1), "u8", "cuda:0"))
        self.assertIsNone(signature[-1])

    @staticmethod
    def _caller():
        caller = NativeMxfp4Caller(
            enabled=True,
            torch=FakeTorch(),
            gemm_a4w4_asm=lambda *args, **kwargs: None,
            shuffle_weight=lambda value, **kwargs: FakeTensor(
                value.shape, dtype=value.dtype, device=value.device, ptr=700
            ),
            shuffle_scale_gemm=lambda value, **kwargs: FakeTensor(
                value.shape, dtype=value.dtype, device=value.device, ptr=800
            ),
            get_gemm_config=lambda *args: {
                "kernelName": EXPECTED_KERNEL,
                "splitK": 0,
            },
            device_fence=lambda: None,
        )
        layer = SimpleNamespace(
            weight=FakeTensor((6144, 2048), ptr=1000),
            weight_scale=FakeTensor((6144, 128), ptr=2000),
            mxfp4_2d=True,
            _mxfp4_2d_shape=(6144, 4096),
        )
        self_assert = caller.register_layer("model.qkv", "qkv_proj", layer)
        if not self_assert:
            raise AssertionError("fake public AITER config should admit the exact QKV weight")
        return caller, layer

    def test_default_off_does_not_touch_optional_runtime_and_uses_plain(self):
        caller = NativeMxfp4Caller()
        called = []
        result = caller.dispatch(
            name="model.qkv",
            projection="qkv_proj",
            activation_fp4=None,
            activation_scale=None,
            weight=None,
            weight_scale=None,
            generation=0,
            output_dtype=None,
            plain_call=lambda: called.append("plain") or "plain-result",
        )
        self.assertEqual(result, "plain-result")
        self.assertEqual(called, ["plain"])

    def test_refit_waits_for_readers_then_publishes_explicit_generation(self):
        caller, layer = self._caller()
        reader_entered = threading.Event()
        allow_reader_exit = threading.Event()
        writer_started = threading.Event()
        writer_done = threading.Event()
        failures = []

        def reader():
            with caller._reader(0):
                reader_entered.set()
                if not allow_reader_exit.wait(2):
                    failures.append("reader timeout")

        def writer():
            writer_started.set()
            try:
                with caller.refit_transaction(1):
                    caller.confirm_refit_commit(
                        1,
                        {
                            "refit_installed": True,
                            "refit_generation": 1,
                            "mxfp4_2d_target_count": 1,
                        },
                        1,
                    )
            except Exception as exc:  # reported in the assertion below
                failures.append(exc)
            finally:
                writer_done.set()

        read_thread = threading.Thread(target=reader)
        write_thread = threading.Thread(target=writer)
        read_thread.start()
        self.assertTrue(reader_entered.wait(1))
        write_thread.start()
        self.assertTrue(writer_started.wait(1))
        self.assertFalse(writer_done.wait(0.05), "refit must wait for active caller leases")
        allow_reader_exit.set()
        read_thread.join(2)
        write_thread.join(2)

        self.assertFalse(read_thread.is_alive())
        self.assertFalse(write_thread.is_alive())
        self.assertEqual(failures, [])
        self.assertEqual(caller.generation, 1)
        self.assertEqual(caller._bindings["model.qkv"].generation, 1)
        self.assertEqual(caller.snapshot()["derived_layout_prepare_calls"], 2)

    def test_missing_complete_native_pair_receipt_keeps_caller_failed_closed(self):
        caller, _layer = self._caller()
        with self.assertRaises(CallerUnavailable):
            with caller.refit_transaction(1):
                caller.confirm_refit_commit(
                    1,
                    {
                        "refit_installed": True,
                        "refit_generation": 1,
                        "mxfp4_2d_target_count": 0,
                    },
                    1,
                )
        receipt = caller.snapshot()
        self.assertTrue(receipt["failed_closed"])
        self.assertIsNone(receipt["pending_generation"])
        self.assertEqual(receipt["generation"], 0)

    def test_storage_rebind_after_complete_pair_fails_closed(self):
        caller, layer = self._caller()
        with self.assertRaises(CallerUnavailable):
            with caller.refit_transaction(1):
                caller.confirm_refit_commit(
                    1,
                    {
                        "refit_installed": True,
                        "refit_generation": 1,
                        "mxfp4_2d_target_count": 1,
                    },
                    1,
                )
                layer.weight._ptr += 1
        self.assertTrue(caller.snapshot()["failed_closed"])
        self.assertEqual(caller.generation, 0)

    def test_worker_hook_publishes_pair_only_at_final_bucket(self):
        caller, layer = self._caller()
        source_path = inspect.getsourcefile(FakeWeightUpdater)
        with open(source_path, "rb") as source_file:
            worker_hash = hashlib.sha256(source_file.read()).hexdigest()
        installed = install_worker_refit_hooks(
            FakeWeightUpdater,
            caller_getter=lambda worker: worker.caller,
            generation_getter=lambda worker: worker.next_generation,
            receipt_getter=lambda worker: worker.get_lumen_refit_receipt(),
            expected_target_count_getter=lambda worker: worker.expected_target_count,
            weight_quantizer=FakeWeightUpdater._copy_into_param,
            enabled=True,
            expected_worker_source_sha256=worker_hash,
            expected_refit_source_sha256=worker_hash,
            expected_quant_main_sha256=worker_hash,
        )
        self.assertTrue(installed)
        worker = FakeWeightUpdater(caller, layer)
        worker.update_weights_from_ipc("ipc-0", {"weight": {}}, is_last=False)
        self.assertEqual(caller.generation, 0)
        self.assertIsNotNone(worker.__dict__.get("_native_mxfp4_refit_cycle_v1"))
        worker.update_weights_from_ipc("ipc-1", {"scale": {}}, is_last=True)
        self.assertEqual(caller.generation, 1)
        self.assertIsNone(worker.__dict__.get("_native_mxfp4_refit_cycle_v1"))
        self.assertEqual(caller._bindings["model.qkv"].source_signature[-1], 1)
        self.assertEqual(caller.snapshot()["registered_layers"], 1)
        self.assertEqual(worker.expected_target_count, 144)
        # The test worker writes via its captured/direct path; the caller still
        # commits only because the native-style receipt attests the full pair.
        self.assertFalse(getattr(FakeWeightUpdater._copy_into_param,
                                 "_native_mxfp4_write_hook_v1", False))


if __name__ == "__main__":
    unittest.main()
