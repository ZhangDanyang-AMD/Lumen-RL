"""Local control-flow checks for the CPU import-preload entry point."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import runpy
import site
import shlex
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ENTRYPOINT = HERE / "cpu_import_preload.py"


def _load_entrypoint():
    spec = importlib.util.spec_from_file_location("m64_cpu_import_preload_tested", ENTRYPOINT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class CpuImportPreloadTests(unittest.TestCase):
    def test_runner_disk_backed_preload_import_does_not_write_pycache(self):
        runner = (ROOT / "run_rack65_model_gate.sh").read_text(encoding="utf-8")
        command_line = next(
            line.strip()
            for line in runner.splitlines()
            if line.strip().startswith("python3 ")
            and '"$IMPORT_EXPECT"' in line
            and "<<'PY'" in line
        )
        command = shlex.split(command_line.split("<<", 1)[0])
        python_flags = command[1:command.index("-")]

        with tempfile.TemporaryDirectory(prefix="m64-disk-backed-preload-") as temporary:
            import_dir = Path(temporary)
            module_path = import_dir / "cpu_import_preload.py"
            shutil.copyfile(ENTRYPOINT, module_path)
            importer = """
import importlib.util
import sys
from pathlib import Path
path = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("disk_backed_cpu_preload", path)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)
assert module.CPU_IMPORT_MODEL_GATE_EVENTS_PATH == "/cbp/fusion-import-preflight/model-gate-events.jsonl"
print("disk-backed import completed")
"""
            result = subprocess.run(
                [sys.executable, *python_flags, "-", str(module_path)],
                input=importer,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("disk-backed import completed", result.stdout)
            self.assertFalse((import_dir / "__pycache__").exists())

    def test_cpu_preflight_receipts_use_an_isolated_pid1_event_namespace(self):
        entry = _load_entrypoint()
        cpu_events_container_path = entry.CPU_IMPORT_MODEL_GATE_EVENTS_PATH
        self.assertEqual(
            cpu_events_container_path,
            "/cbp/fusion-import-preflight/model-gate-events.jsonl",
        )

        runner = (ROOT / "run_rack65_model_gate.sh").read_text(encoding="utf-8")
        self.assertIn(
            "row['expected_env']['NATIVE_MXFP4_MODEL_GATE_EVENTS'] = "
            "preload.CPU_IMPORT_MODEL_GATE_EVENTS_PATH",
            runner,
        )
        self.assertIn(
            '"NATIVE_MXFP4_MODEL_GATE_EVENTS":"/cbp/model-gate-events.jsonl"',
            runner,
        )
        driver = (ROOT / "native-precision-pair-v1/precision_pair_driver.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("if len(parent_installs) != 1:", driver)

        with tempfile.TemporaryDirectory(prefix="m64-pid1-event-isolation-") as temporary:
            root = Path(temporary)
            cpu_rel = cpu_events_container_path.removeprefix("/cbp/").split("/")
            cpu_events = root.joinpath(*cpu_rel)
            formal_events = root / "model-gate-events.jsonl"
            cpu_events.parent.mkdir(parents=True)
            install = {"event": "precision_pair_observer_installed", "pid": 1}
            cpu_events.write_text(json.dumps(install) + "\n", encoding="utf-8")
            formal_events.write_text(json.dumps(install) + "\n", encoding="utf-8")

            formal_rows = [
                json.loads(line)
                for line in formal_events.read_text(encoding="utf-8").splitlines()
            ]
            parent_installs = [
                row for row in formal_rows
                if row.get("event") == "precision_pair_observer_installed"
                and row.get("pid") == 1
            ]
            self.assertEqual(len(parent_installs), 1)

            shared_rows = [
                json.loads(line)
                for path in (cpu_events, formal_events)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                sum(row.get("event") == "precision_pair_observer_installed"
                    and row.get("pid") == 1 for row in shared_rows),
                2,
            )

    def test_parser_requires_real_paths_and_gfx_token(self):
        entry = _load_entrypoint()
        parsed = entry.parse_args([
            "--arch", "gfx950",
            "--native-sitecustomize", str(ROOT / "native-precision-pair-v1/startup/sitecustomize.py"),
            "--import-gate", str(ROOT / "fusion-import-gate/import_gate.py"),
        ])
        self.assertEqual(parsed.arch, "gfx950")
        self.assertTrue(parsed.native_sitecustomize.is_file())
        self.assertTrue(parsed.import_gate.is_file())
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                entry.parse_args([
                    "--arch", "x86_64",
                    "--native-sitecustomize", str(parsed.native_sitecustomize),
                    "--import-gate", str(parsed.import_gate),
                ])
        self.assertEqual(raised.exception.code, 2)

    def test_entrypoint_runs_guard_arch_preload_real_startup_then_no_gpu_gate(self):
        entry = _load_entrypoint()
        events = []
        child_envs = []
        original_env = os.environ.copy()
        original_argv = sys.argv[:]
        original_path = sys.path[:]
        original_check_output = subprocess.check_output
        startup_file = HERE / "sitecustomize.py"
        native_path = ROOT / "native-precision-pair-v1/startup/sitecustomize.py"
        gate_path = ROOT / "fusion-import-gate/import_gate.py"

        def fake_check_output(*args, **kwargs):
            child_envs.append(kwargs.get("env"))
            return b"compiler-ok"

        arch = types.ModuleType("aiter.ops.triton.utils._triton.arch_info")
        arch._CACHED_ARCH = "unset"
        packages = {
            name: types.ModuleType(name)
            for name in (
                "aiter", "aiter.ops", "aiter.ops.triton", "aiter.ops.triton.utils",
                "aiter.ops.triton.utils._triton",
            )
        }
        for module in packages.values():
            module.__path__ = []
        packages["aiter.ops.triton.utils._triton.arch_info"] = arch

        observer = types.ModuleType("precision_pair_observer")
        observer._wrap_model_runner = lambda module: None
        bootstrap = types.ModuleType("fusion_startup_bootstrap")

        def install_bootstrap():
            events.append(("bootstrap", arch._CACHED_ARCH, os.environ.get("GPU_ARCHS")))

        bootstrap.install_after_precision_pair_startup = install_bootstrap
        import_gate = types.ModuleType("import_gate")
        import_gate.require_current_process = lambda: events.append(("require_receipt",))
        torch = types.ModuleType("torch")

        def fake_cuda_initialized():
            events.append(("cuda_precheck",))
            return False

        torch.cuda = types.SimpleNamespace(is_initialized=fake_cuda_initialized)
        fake_modules = {
            **packages,
            "precision_pair_observer": observer,
            "fusion_startup_bootstrap": bootstrap,
            "import_gate": import_gate,
            "torch": torch,
        }

        def fake_run_path(path, run_name=None):
            resolved = Path(path).resolve()
            if resolved == native_path.resolve():
                events.append(("native_startup", callable(subprocess.check_output)))
                subprocess.check_output(["/fake/hipcc", "--version"])
                events.append(("hipcc_child_env", child_envs[-1]))
                events.append(("parent_mode_after_hipcc", os.environ.get("M64_FUSION_RUN_MODE")))
                return {}
            if resolved == gate_path.resolve():
                events.append(("import_gate", tuple(sys.argv), run_name))
                return {}
            raise AssertionError(f"unexpected run_path target: {resolved}")

        def fake_site_main():
            events.append(("site_main", arch._CACHED_ARCH))
            spec = importlib.util.spec_from_file_location("m64_real_startup_sitecustomize", startup_file)
            startup_module = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(startup_module)

        try:
            os.environ["M64_FUSION_RUN_MODE"] = "verify"
            os.environ.pop("M64_FUSION_OBSERVER", None)
            os.environ.pop("GPU_ARCHS", None)
            for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
                os.environ[name] = "-1"
            sys.argv = [str(ENTRYPOINT)]
            if str(HERE) not in sys.path:
                sys.path.insert(0, str(HERE))
            with patch.dict(sys.modules, fake_modules, clear=False), \
                 patch.object(subprocess, "check_output", fake_check_output), \
                 patch.object(runpy, "run_path", side_effect=fake_run_path), \
                 patch.object(site, "venv", side_effect=lambda _: events.append(("venv",))), \
                 patch.object(site, "addsitepackages", side_effect=lambda _: events.append(("sitepackages",))), \
                 patch.object(site, "main", side_effect=fake_site_main), \
                 patch.object(Path, "exists", autospec=True,
                              side_effect=lambda path: False if path.as_posix() == "/dev/kfd" else path.is_file()):
                result = entry.main([
                    "--arch", "gfx950",
                    "--native-sitecustomize", str(native_path),
                    "--import-gate", str(gate_path),
                ])
        finally:
            subprocess.check_output = original_check_output
            os.environ.clear()
            os.environ.update(original_env)
            sys.argv = original_argv
            sys.path[:] = original_path

        self.assertEqual(result, 0)
        self.assertEqual(arch._CACHED_ARCH, "gfx950")
        self.assertEqual(child_envs[-1].get("M64_FUSION_RUN_MODE"), None)
        self.assertIn(("parent_mode_after_hipcc", "verify"), events)
        self.assertIn(("bootstrap", "gfx950", "gfx950"), events)
        self.assertIn(("cuda_precheck",), events)
        self.assertEqual(events[-1], ("import_gate", (str(gate_path.resolve()), "--require-no-gpu"), "__main__"))
        self.assertLess(next(i for i, e in enumerate(events) if e[0] == "native_startup"),
                        next(i for i, e in enumerate(events) if e[0] == "site_main"))
        self.assertLess(next(i for i, e in enumerate(events) if e[0] == "sitepackages"),
                        next(i for i, e in enumerate(events) if e[0] == "cuda_precheck"))
        self.assertLess(next(i for i, e in enumerate(events) if e[0] == "cuda_precheck"),
                        next(i for i, e in enumerate(events) if e[0] == "native_startup"))
        self.assertLess(next(i for i, e in enumerate(events) if e[0] == "bootstrap"),
                        next(i for i, e in enumerate(events) if e[0] == "import_gate"))

    def test_cpu_entrypoint_rejects_gpu_visibility_before_torch_or_aiter_import(self):
        entry = _load_entrypoint()
        old_values = {name: os.environ.get(name) for name in entry._GPU_VISIBILITY}
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
            os.environ["HIP_VISIBLE_DEVICES"] = "-1"
            os.environ["ROCR_VISIBLE_DEVICES"] = "-1"
            with patch.object(Path, "exists", autospec=True, return_value=False), \
                 patch("builtins.__import__", wraps=__import__) as tracked_import:
                with self.assertRaisesRegex(RuntimeError, "CUDA_VISIBLE_DEVICES=-1"):
                    entry.assert_cpu_device_isolation()
            imported_names = [call.args[0] for call in tracked_import.call_args_list]
            self.assertNotIn("torch", imported_names)
            self.assertFalse(any(name == "aiter" or name.startswith("aiter.") for name in imported_names))
        finally:
            for name, value in old_values.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def test_cpu_entrypoint_rejects_visible_kfd_before_torch_or_arch_import(self):
        entry = _load_entrypoint()
        with patch.object(Path, "exists", autospec=True, return_value=True), \
             patch("builtins.__import__", wraps=__import__) as tracked_import:
            with self.assertRaisesRegex(RuntimeError, "/dev/kfd"):
                entry.assert_cpu_device_isolation()
        imported_names = [call.args[0] for call in tracked_import.call_args_list]
        self.assertNotIn("torch", imported_names)
        self.assertFalse(any(name == "aiter" or name.startswith("aiter.") for name in imported_names))

    def test_python_s_imports_disk_backed_torch_only_after_site_paths(self):
        with tempfile.TemporaryDirectory(prefix="m64-cpu-site-path-") as temporary:
            prefix = Path(temporary)
            site_packages = prefix / "Lib" / "site-packages"
            site_packages.mkdir(parents=True)
            torch_file = site_packages / "torch.py"
            torch_file.write_text(
                "class _Cuda:\n"
                "    @staticmethod\n"
                "    def is_initialized():\n"
                "        return False\n"
                "cuda = _Cuda()\n",
                encoding="utf-8",
            )
            program = "\n".join((
                "import importlib.util, pathlib, site, sys",
                f"sys.path.insert(0, {str(HERE)!r})",
                "import cpu_import_preload as preload",
                "assert importlib.util.find_spec('torch') is None",
                "preload.assert_cpu_device_isolation()",
                "real_venv = site.venv",
                f"site.venv = lambda paths: (real_venv(paths), setattr(site, 'PREFIXES', [{str(prefix)!r}]))",
                "preload.initialize_cpu_site_and_check_torch()",
                "import torch",
                f"assert pathlib.Path(torch.__file__).resolve() == pathlib.Path({str(torch_file)!r}).resolve()",
            ))
            environment = os.environ.copy()
            environment.pop("PYTHONPATH", None)
            environment["PYTHONDONTWRITEBYTECODE"] = "1"
            for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
                environment[name] = "-1"
            result = subprocess.run(
                [sys.executable, "-S", "-c", program],
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
