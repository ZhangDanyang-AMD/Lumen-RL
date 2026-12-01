from __future__ import annotations

import builtins
import importlib.util
import json
import os
import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import mlp_gemm_config_adapter as adapter


STARTUP = Path(__file__).parent / "startup" / "sitecustomize.py"
TARGET = "lumenrl.engine.inference.atom_patch.quant_main"
SYS_MARKERS = (
    "_native_mxfp4_mlp_config_adapter_startup_v1",
    "_native_mxfp4_mlp_config_adapter_handle_v1",
    "_native_mxfp4_mlp_config_adapter_installing_v1",
    "_native_mxfp4_mlp_config_adapter_failure_v1",
)


class FakeHandle:
    def __init__(self):
        self.receipt = {
            "schema": "native-mxfp4-mlp-config-adapter-dispatch.v1",
            "status": "installed",
            "source_sha256": {},
        }

    def snapshot(self):
        return self.receipt

    def write_receipt(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.receipt), encoding="utf-8")


class StartupSitecustomizeTests(unittest.TestCase):
    def setUp(self):
        self.original_import = builtins.__import__
        self.addCleanup(setattr, builtins, "__import__", self.original_import)

    def tearDown(self):
        for marker in SYS_MARKERS:
            if hasattr(sys, marker):
                delattr(sys, marker)

    @staticmethod
    def make_base(root: Path) -> Path:
        startup = root / "startup"
        startup.mkdir(parents=True)
        path = startup / "sitecustomize.py"
        path.write_text("import sys\nsys._test_mlp_base_chain_seen = True\n", encoding="utf-8")
        return path

    def test_default_off_chains_base_writes_disabled_receipt_and_keeps_import(self):
        original_import = builtins.__import__
        previous = getattr(sys, "_test_mlp_base_chain_seen", None)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "base"
            self.make_base(root)
            receipts = Path(temp) / "receipts"
            with mock.patch.dict(
                os.environ,
                {
                    "NATIVE_PRECISION_PAIR_ROOT": str(root),
                    "NATIVE_MXFP4_MLP_CONFIG_RECEIPT_DIR": str(receipts),
                    "LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM": "0",
                    "NATIVE_MXFP4_MLP_CONFIG_ADAPTER": "0",
                },
            ):
                runpy.run_path(str(STARTUP))
            snapshot = json.loads((receipts / f"worker-{os.getpid()}.json").read_text())
            self.assertTrue(getattr(sys, "_test_mlp_base_chain_seen", False))
            self.assertEqual(snapshot["status"], "disabled")
            self.assertIs(snapshot["enabled"], False)
            self.assertTrue(all(row["count"] == 0 for row in snapshot["candidate_dispatches_by_m"].values()))
            self.assertIs(builtins.__import__, original_import)
            self.assertTrue((receipts / "startup-markers.jsonl").is_file())
        if previous is None:
            if hasattr(sys, "_test_mlp_base_chain_seen"):
                delattr(sys, "_test_mlp_base_chain_seen")
        else:
            setattr(sys, "_test_mlp_base_chain_seen", previous)

    def test_candidate_waits_for_quant_main_install_then_installs_once(self):
        original_import = builtins.__import__
        old_target = sys.modules.get(TARGET)
        old_linear = sys.modules.get("atom.model_ops.linear")
        alias_name = "aiter.ops.triton.gemm.basic.gemm_afp4wfp4"
        old_alias = sys.modules.get(alias_name)

        def public_gemm(*args, **kwargs):
            return None

        linear = types.ModuleType("atom.model_ops.linear")
        linear.__file__ = __file__
        linear.gemm_afp4wfp4 = public_gemm
        linear.__spec__ = importlib.util.spec_from_loader(linear.__name__, loader=None)
        alias = types.ModuleType(alias_name)
        alias.__file__ = __file__
        alias.gemm_afp4wfp4 = public_gemm
        alias.__spec__ = importlib.util.spec_from_loader(alias_name, loader=None)

        native = types.ModuleType(TARGET)
        native.__file__ = __file__
        native.__spec__ = importlib.util.spec_from_loader(TARGET, loader=None)
        native._INSTALLED = False
        native._gemm_2d = lambda *_args, **_kwargs: None

        def original_install():
            native._INSTALLED = True
            return True

        native.install = original_install
        sys.modules[TARGET] = native
        sys.modules["atom.model_ops.linear"] = linear
        sys.modules[alias_name] = alias
        handle = FakeHandle()

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "base"
            self.make_base(root)
            receipts = Path(temp) / "receipts"
            with mock.patch.dict(
                os.environ,
                {
                    "NATIVE_PRECISION_PAIR_ROOT": str(root),
                    "NATIVE_MXFP4_MLP_CONFIG_RECEIPT_DIR": str(receipts),
                    "LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM": "0",
                    "NATIVE_MXFP4_MLP_CONFIG_ADAPTER": "1",
                },
            ), mock.patch.object(adapter, "install_native_gemm_config_adapter", return_value=handle) as installer:
                runpy.run_path(str(STARTUP))
                self.assertFalse(installer.called)
                self.assertFalse(hasattr(sys, "_native_mxfp4_mlp_config_adapter_handle_v1"))
                native.install()
                self.assertTrue(installer.called)
                self.assertIs(getattr(sys, "_native_mxfp4_mlp_config_adapter_handle_v1"), handle)
            snapshot = json.loads((receipts / f"worker-{os.getpid()}.json").read_text())
            self.assertTrue((receipts / "startup-markers.jsonl").is_file())
            self.assertEqual(snapshot["schema"], "native-mxfp4-mlp-config-adapter-dispatch.v1")

        builtins.__import__ = original_import
        if old_target is None:
            sys.modules.pop(TARGET, None)
        else:
            sys.modules[TARGET] = old_target
        if old_linear is None:
            sys.modules.pop("atom.model_ops.linear", None)
        else:
            sys.modules["atom.model_ops.linear"] = old_linear
        if old_alias is None:
            sys.modules.pop(alias_name, None)
        else:
            sys.modules[alias_name] = old_alias

    def test_custom_linear_loader_defers_adapter_until_outer_import_finishes(self):
        old_target = sys.modules.get(TARGET)
        old_linear = sys.modules.get("atom.model_ops.linear")
        alias_name = "aiter.ops.triton.gemm.basic.gemm_afp4wfp4"
        old_alias = sys.modules.get(alias_name)

        def public_gemm(*args, **kwargs):
            return None

        linear = types.ModuleType("atom.model_ops.linear")
        linear.__file__ = __file__
        linear.gemm_afp4wfp4 = public_gemm
        linear.__spec__ = importlib.util.spec_from_loader(linear.__name__, loader=None)
        # ATOM's custom loader calls quant_main.install from inside its
        # exec_module, before importlib clears this flag.
        linear.__spec__._initializing = True
        alias = types.ModuleType(alias_name)
        alias.__file__ = __file__
        alias.gemm_afp4wfp4 = public_gemm
        alias.__spec__ = importlib.util.spec_from_loader(alias_name, loader=None)

        native = types.ModuleType(TARGET)
        native.__file__ = __file__
        native.__spec__ = importlib.util.spec_from_loader(TARGET, loader=None)
        native._INSTALLED = False
        native._gemm_2d = lambda *_args, **_kwargs: None

        def original_install():
            native._INSTALLED = True
            # This import callback used to see _INSTALLED=True and raise while
            # linear.__spec__._initializing was still true.
            builtins.__import__("decimal")
            return True

        native.install = original_install
        sys.modules[TARGET] = native
        sys.modules["atom.model_ops.linear"] = linear
        sys.modules[alias_name] = alias
        handle = FakeHandle()

        try:
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp) / "base"
                self.make_base(root)
                receipts = Path(temp) / "receipts"
                with mock.patch.dict(
                    os.environ,
                    {
                        "NATIVE_PRECISION_PAIR_ROOT": str(root),
                        "NATIVE_MXFP4_MLP_CONFIG_RECEIPT_DIR": str(receipts),
                        "LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM": "0",
                        "NATIVE_MXFP4_MLP_CONFIG_ADAPTER": "1",
                    },
                ), mock.patch.object(adapter, "install_native_gemm_config_adapter", return_value=handle) as installer:
                    runpy.run_path(str(STARTUP))
                    native.install()
                    self.assertFalse(installer.called)
                    self.assertFalse(hasattr(sys, "_native_mxfp4_mlp_config_adapter_failure_v1"))

                    # Importlib has now returned from the complete custom loader.
                    linear.__spec__._initializing = False
                    builtins.__import__("json")
                    self.assertEqual(installer.call_count, 1)
                    self.assertIs(
                        getattr(sys, "_native_mxfp4_mlp_config_adapter_handle_v1"),
                        handle,
                    )
                    self.assertFalse(getattr(builtins.__import__, "_native_mxfp4_mlp_config_adapter_import_wrapper_v1", False))

                receipt = json.loads((receipts / f"worker-{os.getpid()}.json").read_text())
                self.assertEqual(receipt["status"], "installed")
                marker_rows = [
                    json.loads(line)
                    for line in (receipts / "startup-markers.jsonl").read_text().splitlines()
                ]
                self.assertTrue(any(row["event"] == "mlp_config_adapter_installed" for row in marker_rows))
        finally:
            for marker in SYS_MARKERS:
                if hasattr(sys, marker):
                    delattr(sys, marker)
            if old_target is None:
                sys.modules.pop(TARGET, None)
            else:
                sys.modules[TARGET] = old_target
            if old_linear is None:
                sys.modules.pop("atom.model_ops.linear", None)
            else:
                sys.modules["atom.model_ops.linear"] = old_linear
            if old_alias is None:
                sys.modules.pop(alias_name, None)
            else:
                sys.modules[alias_name] = old_alias

    def test_pin_failure_is_receipted_and_import_hook_is_removed(self):
        old_target = sys.modules.get(TARGET)
        old_linear = sys.modules.get("atom.model_ops.linear")
        alias_name = "aiter.ops.triton.gemm.basic.gemm_afp4wfp4"
        old_alias = sys.modules.get(alias_name)

        def public_gemm(*args, **kwargs):
            return None

        linear = types.ModuleType("atom.model_ops.linear")
        linear.__file__ = __file__
        linear.gemm_afp4wfp4 = public_gemm
        linear.__spec__ = importlib.util.spec_from_loader(linear.__name__, loader=None)
        alias = types.ModuleType(alias_name)
        alias.__file__ = __file__
        alias.gemm_afp4wfp4 = public_gemm
        alias.__spec__ = importlib.util.spec_from_loader(alias_name, loader=None)

        native = types.ModuleType(TARGET)
        native.__file__ = __file__
        native.__spec__ = importlib.util.spec_from_loader(TARGET, loader=None)
        native._INSTALLED = False
        native._gemm_2d = lambda *_args, **_kwargs: None
        native.install = lambda: setattr(native, "_INSTALLED", True)
        sys.modules[TARGET] = native
        sys.modules["atom.model_ops.linear"] = linear
        sys.modules[alias_name] = alias

        try:
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp) / "base"
                self.make_base(root)
                receipts = Path(temp) / "receipts"
                with mock.patch.dict(
                    os.environ,
                    {
                        "NATIVE_PRECISION_PAIR_ROOT": str(root),
                        "NATIVE_MXFP4_MLP_CONFIG_RECEIPT_DIR": str(receipts),
                        "LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM": "0",
                        "NATIVE_MXFP4_MLP_CONFIG_ADAPTER": "1",
                    },
                ), mock.patch.object(
                    adapter,
                    "install_native_gemm_config_adapter",
                    side_effect=adapter.AdapterUnavailable("source pin mismatch: linear"),
                ):
                    runpy.run_path(str(STARTUP))
                    with self.assertRaisesRegex(adapter.AdapterUnavailable, "source pin mismatch: linear"):
                        native.install()

                receipt = json.loads((receipts / f"worker-{os.getpid()}.json").read_text())
                self.assertEqual(receipt["status"], "failed")
                self.assertEqual(receipt["failure"]["stage"], "adapter_install")
                self.assertIn("source pin mismatch: linear", receipt["failure"]["message"])
                self.assertIn("AdapterUnavailable", receipt["failure"]["traceback"])
                self.assertFalse(getattr(builtins.__import__, "_native_mxfp4_mlp_config_adapter_import_wrapper_v1", False))
                self.assertTrue(
                    any(
                        json.loads(line)["event"] == "mlp_config_adapter_failed"
                        for line in (receipts / "startup-markers.jsonl").read_text().splitlines()
                    )
                )
        finally:
            for marker in SYS_MARKERS:
                if hasattr(sys, marker):
                    delattr(sys, marker)
            if old_target is None:
                sys.modules.pop(TARGET, None)
            else:
                sys.modules[TARGET] = old_target
            if old_linear is None:
                sys.modules.pop("atom.model_ops.linear", None)
            else:
                sys.modules["atom.model_ops.linear"] = old_linear
            if old_alias is None:
                sys.modules.pop(alias_name, None)
            else:
                sys.modules[alias_name] = old_alias


if __name__ == "__main__":
    unittest.main()
