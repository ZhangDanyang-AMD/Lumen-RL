from __future__ import annotations

import os
import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path
from types import SimpleNamespace

import native_startup_adapter
from native_startup_adapter import ENABLE_ENV, install, wrap_model_runner_module
from native_inventory import BASE_CONFIG_FIELDS, SOURCE_PINS, load_trusted_inventory


class StartupAdapterTests(unittest.TestCase):
    def test_generated_inventory_matches_quant_receipt_without_using_it_as_input(self):
        inventory = load_trusted_inventory()
        self.assertEqual(len(inventory["target_names"]), 144)
        self.assertEqual(len(inventory["selected_layer_names"]), 72)
        receipt_path = Path(__file__).resolve().parents[2] / "outputs" / "native-final3-mx-v2-terminal-evidence" / "online_quant_info_20261129_165042_895883406.json"
        import json

        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        observed_targets = {f"{entry['layer']}.weight" for entry in receipt["layers"]}
        observed_selected = {
            entry["layer"] for entry in receipt["layers"]
            if entry["layer"].endswith((".self_attn.qkv_proj", ".self_attn.o_proj"))
        }
        self.assertEqual(set(inventory["target_names"]), observed_targets)
        self.assertEqual(set(inventory["selected_layer_names"]), observed_selected)

    def test_runtime_model_config_must_match_base_hash_and_fields(self):
        with tempfile.TemporaryDirectory() as model_dir:
            config_path = Path(model_dir) / "config.json"
            config_path.write_text(json.dumps(BASE_CONFIG_FIELDS), encoding="utf-8")
            runner_config = SimpleNamespace(
                model=model_dir,
                hf_config=SimpleNamespace(**BASE_CONFIG_FIELDS),
            )
            pinned_hash = SOURCE_PINS["hf_model_config"]["sha256"]
            with mock.patch.object(native_startup_adapter, "_sha256", return_value=pinned_hash):
                self.assertEqual(
                    native_startup_adapter._validate_base_model_config(runner_config),
                    pinned_hash,
                )

            with mock.patch.object(native_startup_adapter, "_sha256", return_value="wrong"):
                with self.assertRaisesRegex(RuntimeError, "config drift"):
                    native_startup_adapter._validate_base_model_config(runner_config)

            with mock.patch.object(native_startup_adapter, "_sha256", return_value=pinned_hash):
                bad_hf_config = SimpleNamespace(**{**BASE_CONFIG_FIELDS, "hidden_size": 1})
                runner_config.hf_config = bad_hf_config
                with self.assertRaisesRegex(RuntimeError, "loaded HF config field drift: hidden_size"):
                    native_startup_adapter._validate_base_model_config(runner_config)

    def test_default_off_does_not_install_an_import_hook(self):
        previous = os.environ.pop(ENABLE_ENV, None)
        try:
            self.assertFalse(install())
        finally:
            if previous is not None:
                os.environ[ENABLE_ENV] = previous

    def test_runner_adapter_runs_only_after_native_model_load_returns(self):
        events = []

        class FakeModelRunner:
            def _build_and_load_model(self, model_class):
                events.append("native-load-start")
                self.model = model_class()
                events.append("native-load-finished")
                return "native-result"

        source_path = Path(__file__).resolve().parents[2] / "outputs" / "atom-public-sampling-source-v1" / "model_engine" / "model_runner.py"
        module = SimpleNamespace(__file__=str(source_path), ModelRunner=FakeModelRunner)

        def after_load(runner):
            self.assertIsNotNone(runner.model)
            events.append("native-caller-attached")

        previous = os.environ.get(ENABLE_ENV)
        os.environ[ENABLE_ENV] = "1"
        try:
            self.assertTrue(wrap_model_runner_module(module, after_load=after_load))
            result = FakeModelRunner()._build_and_load_model(lambda: object())
        finally:
            if previous is None:
                os.environ.pop(ENABLE_ENV, None)
            else:
                os.environ[ENABLE_ENV] = previous
        self.assertEqual(result, "native-result")
        self.assertEqual(
            events,
            ["native-load-start", "native-load-finished", "native-caller-attached"],
        )


if __name__ == "__main__":
    unittest.main()
