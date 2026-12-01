from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

V3_ROOT = Path(__file__).resolve().parent
V2_ROOT = V3_ROOT.parent / "mlp-model-abba-runner-v2" / "native-mxfp4-mlp-config-adapter-v1"
sys.path.insert(0, str(V3_ROOT))
sys.path.insert(1, str(V2_ROOT))

import mlp_gemm_config_adapter as adapter


SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class Activation:
    def __init__(self, shape, dtype="torch.bfloat16"):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype


class Layer:
    def __init__(self, prefix="model.layers.0.mlp.gate_up_proj", *, n=24576, k=4096, target=True):
        self.prefix = prefix
        self.output_size = n
        self.input_size = k
        self.mxfp4_2d = target
        self.weight = object()
        self.weight_scale = object()


class PublicGemm:
    def __init__(self):
        self.calls = []
        self.fail = False

    def __call__(self, x, w, x_scales, w_scales, dtype=None, y=None, config=None,
                 skip_reduce=False, backend=None):
        row = {
            "x": x,
            "w": w,
            "x_scales": x_scales,
            "w_scales": w_scales,
            "dtype": dtype,
            "y": y,
            "config": config,
            "skip_reduce": skip_reduce,
            "backend": backend,
        }
        self.calls.append(row)
        if self.fail:
            raise RuntimeError("public GEMM failure")
        return row


def make_modules():
    public = PublicGemm()

    def original_gemm_2d(linear, layer, x, x_scale, otype):
        return linear.gemm_afp4wfp4(
            x,
            layer.weight,
            "activation-scale",
            layer.weight_scale,
            dtype=otype,
            y="output",
        )

    quant_main = SimpleNamespace(__file__=__file__, _gemm_2d=original_gemm_2d)
    linear = SimpleNamespace(__file__=__file__, gemm_afp4wfp4=public)
    return quant_main, linear, public


class NativeMlpConfigAdapterTests(unittest.TestCase):
    def test_linear_pin_matches_frozen_atom_source_identity(self):
        self.assertEqual(
            adapter.SOURCE_PINS["linear"],
            "99d9c261494c29fb993243588bbd2704447e2d246dba9cedea66e2a4e653f468",
        )

    def install(
        self,
        quant_main,
        linear,
        *,
        backend_resolver=lambda _fn: "triton",
        architecture_resolver=lambda _x: "gfx950",
    ):
        with mock.patch.dict(os.environ, {adapter.OPT_IN_ENV: "1"}):
            return adapter.install_native_gemm_config_adapter(
                quant_main,
                linear,
                backend_resolver=backend_resolver,
                architecture_resolver=architecture_resolver,
                source_pins={
                    "quant_main": SOURCE_HASH,
                    "linear": SOURCE_HASH,
                    "gemm_wrapper": SOURCE_HASH,
                },
            )

    def invoke(self, quant_main, linear, layer=None, x=None, output_dtype="torch.bfloat16"):
        layer = layer or Layer()
        x = x or Activation((1, 4096))
        return quant_main._gemm_2d(linear, layer, x, None, output_dtype)

    def test_opt_out_leaves_both_native_and_public_callsites_unpatched(self):
        quant_main, linear, public = make_modules()
        original = quant_main._gemm_2d

        with mock.patch.dict(os.environ, {}, clear=True):
            result = adapter.install_native_gemm_config_adapter(quant_main, linear)

        self.assertIsNone(result)
        self.assertIs(quant_main._gemm_2d, original)
        self.assertIs(linear.gemm_afp4wfp4, public)

    def test_installs_candidate_only_for_exact_gate_up_shape_and_measured_m(self):
        quant_main, linear, public = make_modules()
        handle = self.install(quant_main, linear)

        for m in (1, 8, 32, 64):
            self.invoke(quant_main, linear, x=Activation((m, 4096)))
            row = public.calls[-1]
            self.assertEqual(row["config"], adapter.CANDIDATE_CONFIGS[m])
            self.assertIsNone(row["backend"])

        self.assertEqual(handle.snapshot()["candidate_dispatches_by_m"]["1"]["count"], 1)
        self.assertEqual(handle.snapshot()["candidate_dispatches_by_m"]["8"]["count"], 1)
        self.assertEqual(handle.snapshot()["candidate_dispatches_by_m"]["32"]["count"], 1)
        self.assertEqual(handle.snapshot()["candidate_dispatches_by_m"]["64"]["count"], 1)

    def test_gate_up_config_dispatch_preserves_public_gemm_binding(self):
        quant_main, linear, public = make_modules()
        delegated_config = object()
        observed_linear = []
        linear.runtime_config = delegated_config

        def native_gemm_2d(linear_arg, layer, x, x_scale, otype):
            observed_linear.append(linear_arg)
            self.assertIs(linear_arg.runtime_config, delegated_config)
            return linear_arg.gemm_afp4wfp4(
                x,
                layer.weight,
                "activation-scale",
                layer.weight_scale,
                dtype=otype,
                y="output",
            )

        quant_main._gemm_2d = native_gemm_2d
        handle = self.install(quant_main, linear)
        original_public = linear.gemm_afp4wfp4

        self.invoke(quant_main, linear, x=Activation((8, 4096)))

        self.assertEqual(public.calls[0]["config"], adapter.CANDIDATE_CONFIGS[8])
        self.assertIsNot(observed_linear[0], linear)
        self.assertIs(linear.gemm_afp4wfp4, original_public)
        self.assertIs(linear.gemm_afp4wfp4, public)
        handle.close()
        self.assertIs(linear.gemm_afp4wfp4, public)

    def test_nearby_m_and_non_gate_up_layers_keep_original_none_config(self):
        quant_main, linear, public = make_modules()
        handle = self.install(quant_main, linear)

        self.invoke(quant_main, linear, x=Activation((2, 4096)))
        self.invoke(
            quant_main, linear,
            layer=Layer(prefix="model.layers.0.mlp.down_proj", n=4096, k=12288),
            x=Activation((32, 12288)),
        )
        self.invoke(
            quant_main, linear,
            layer=Layer(prefix="model.layers.0.mlp.gate_up_proj", n=4096, k=4096),
            x=Activation((32, 4096)),
        )
        self.invoke(
            quant_main, linear,
            layer=Layer(prefix="model.layers.0.mlp.gate_up_proj", target=False),
            x=Activation((32, 4096)),
        )
        self.invoke(
            quant_main, linear,
            layer=Layer(prefix="gate_up_proj"),
            x=Activation((32, 4096)),
        )

        self.assertEqual(len(public.calls), 5)
        self.assertTrue(all(row["config"] is None for row in public.calls))
        self.assertTrue(
            all(
                row["count"] == 0
                for row in handle.snapshot()["candidate_dispatches_by_m"].values()
            )
        )

    def test_explicit_gluon_public_call_keeps_none_config(self):
        quant_main, linear, public = make_modules()
        self.install(quant_main, linear)

        token = adapter._NATIVE_CALL_CONTEXT.set(1)
        try:
            linear.gemm_afp4wfp4(
                Activation((1, 4096)), Layer().weight, "x", Layer().weight_scale,
                dtype="torch.bfloat16", backend="gluon",
            )
        finally:
            adapter._NATIVE_CALL_CONTEXT.reset(token)
        self.assertIsNone(public.calls[0]["config"])

    def test_backend_none_resolving_to_gluon_keeps_none_config(self):
        quant_main, linear, public = make_modules()
        self.install(quant_main, linear, backend_resolver=lambda _fn: "gluon")

        self.invoke(quant_main, linear, x=Activation((1, 4096)))

        self.assertIsNone(public.calls[0]["config"])

    def test_injected_default_backend_policy_must_resolve_to_triton(self):
        quant_main, linear, public = make_modules()
        self.install(quant_main, linear, backend_resolver=lambda _fn: "gluon")

        self.invoke(quant_main, linear, x=Activation((8, 4096)))

        self.assertIsNone(public.calls[0]["config"])

    def test_candidate_is_disabled_without_gfx950_architecture_evidence(self):
        quant_main, linear, public = make_modules()
        self.install(quant_main, linear, architecture_resolver=lambda _x: "gfx942")

        self.invoke(quant_main, linear, x=Activation((8, 4096)))

        self.assertIsNone(public.calls[0]["config"])

    def test_explicit_config_is_preserved_even_for_a_qualifying_shape(self):
        quant_main, linear, public = make_modules()
        self.install(quant_main, linear)
        explicit = {"custom": "caller-owned"}

        linear.gemm_afp4wfp4(
            Activation((1, 4096)), Layer().weight, "x", Layer().weight_scale,
            dtype="torch.bfloat16", config=explicit,
        )

        self.assertIs(public.calls[0]["config"], explicit)

    def test_layer_context_resets_after_public_gemm_exception(self):
        quant_main, linear, public = make_modules()
        self.install(quant_main, linear)
        public.fail = True

        with self.assertRaisesRegex(RuntimeError, "public GEMM failure"):
            self.invoke(quant_main, linear)

        public.fail = False
        linear.gemm_afp4wfp4(
            Activation((1, 4096)), Layer().weight, "x", Layer().weight_scale,
            dtype="torch.bfloat16",
        )
        self.assertIsNone(public.calls[-1]["config"])

    def test_dispatch_receipt_binds_each_candidate_count_config_and_source(self):
        quant_main, linear, _public = make_modules()
        handle = self.install(quant_main, linear)
        self.invoke(quant_main, linear, x=Activation((8, 4096)))

        receipt = handle.snapshot()
        row = receipt["candidate_dispatches_by_m"]["8"]
        self.assertEqual(row["count"], 1)
        self.assertEqual(row["selected_config_sha256"], adapter.config_sha256(adapter.CANDIDATE_CONFIGS[8]))
        self.assertEqual(row["config_evidence_sha256"], adapter.CONFIG_EVIDENCE_SHA256[8])
        self.assertEqual(row["gemm_wrapper_sha256"], SOURCE_HASH)
        self.assertEqual(receipt["count_semantics"], "successful_public_python_dispatch_calls; graph replays are not counted")

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "dispatch-receipt.json"
            handle.write_receipt(path)
            saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(saved, receipt)

    def test_source_hash_drift_fails_closed_before_either_wrapper_is_patched(self):
        quant_main, linear, public = make_modules()
        original = quant_main._gemm_2d

        with mock.patch.dict(os.environ, {adapter.OPT_IN_ENV: "1"}):
            with self.assertRaises(adapter.AdapterUnavailable):
                adapter.install_native_gemm_config_adapter(
                    quant_main,
                    linear,
                    source_pins={
                        "quant_main": "0" * 64,
                        "linear": SOURCE_HASH,
                        "gemm_wrapper": SOURCE_HASH,
                    },
                )

        self.assertIs(quant_main._gemm_2d, original)
        self.assertIs(linear.gemm_afp4wfp4, public)


if __name__ == "__main__":
    unittest.main()
