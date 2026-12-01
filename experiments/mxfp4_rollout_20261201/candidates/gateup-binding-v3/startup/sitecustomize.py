"""Chain the precision-pair startup and optionally install the MLP config adapter.

The candidate is isolated from the separate B hook. When disabled, this module
records a disabled receipt and does not patch Python imports or GEMM callsites.
"""

from __future__ import annotations

import ast
import builtins
import functools
import hashlib
import importlib
import json
import os
import runpy
import sys
import threading
import traceback
from pathlib import Path


_ROOT_ENV = "NATIVE_PRECISION_PAIR_ROOT"
_RECEIPT_DIR_ENV = "NATIVE_MXFP4_MLP_CONFIG_RECEIPT_DIR"
_OPT_IN_ENV = "NATIVE_MXFP4_MLP_CONFIG_ADAPTER"
_ASM_ENV = "LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM"
_TARGET = "lumenrl.engine.inference.atom_patch.quant_main"
_STARTUP_MARKER = "_native_mxfp4_mlp_config_adapter_startup_v1"
_HANDLE_MARKER = "_native_mxfp4_mlp_config_adapter_handle_v1"
_IMPORT_WRAPPER_MARKER = "_native_mxfp4_mlp_config_adapter_import_wrapper_v1"
_INSTALLING_MARKER = "_native_mxfp4_mlp_config_adapter_installing_v1"
_INSTALL_METHOD_MARKER = "_native_mxfp4_mlp_config_adapter_install_method_v1"
_NATIVE_INSTALL_ACTIVE_MARKER = "_native_mxfp4_mlp_config_adapter_native_install_active_v1"
_FAILURE_MARKER = "_native_mxfp4_mlp_config_adapter_failure_v1"
_IMPORT_LOCK = threading.RLock()
_ORIGINAL_IMPORT = builtins.__import__


def _append_marker(receipt_dir: Path, payload: dict) -> None:
    receipt_dir.mkdir(parents=True, exist_ok=True)
    path = receipt_dir / "startup-markers.jsonl"
    raw = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        if os.write(fd, raw) != len(raw):
            raise RuntimeError("short write while recording MLP adapter startup marker")
    finally:
        os.close(fd)


def _write_worker_snapshot(receipt_dir: Path, payload: dict) -> None:
    path = receipt_dir / f"worker-{os.getpid()}.json"
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _restore_import_watch() -> None:
    current = builtins.__import__
    if getattr(current, _IMPORT_WRAPPER_MARKER, False):
        builtins.__import__ = _ORIGINAL_IMPORT


def _record_failure(receipt_dir: Path, stage: str, error: BaseException) -> None:
    """Persist the original startup failure and stop intercepting imports."""
    setattr(sys, _FAILURE_MARKER, True)
    _restore_import_watch()
    try:
        import mlp_gemm_config_adapter as adapter

        receipt = adapter.disabled_receipt("candidate adapter startup failed")
        receipt.update(
            status="failed",
            enabled=True,
            failure={
                "stage": stage,
                "type": type(error).__name__,
                "message": str(error),
                "traceback": "".join(traceback.format_exception(error)),
            },
        )
        _write_worker_snapshot(receipt_dir, receipt)
        _append_marker(
            receipt_dir,
            {
                "event": "mlp_config_adapter_failed",
                "pid": os.getpid(),
                "stage": stage,
                "error_type": type(error).__name__,
                "error": str(error),
                "status": "failed",
            },
        )
    except Exception as receipt_error:
        try:
            error.add_note(
                "MLP adapter failure receipt could not be written: "
                f"{type(receipt_error).__name__}: {receipt_error}"
            )
        except Exception:
            pass


def _after_fork_child() -> None:
    global _IMPORT_LOCK
    _IMPORT_LOCK = threading.RLock()


def _chain_precision_pair_startup() -> Path:
    root_value = os.environ.get(_ROOT_ENV)
    if not root_value:
        raise RuntimeError(f"{_ROOT_ENV} is required for MLP config adapter startup")
    root = Path(root_value).resolve(strict=True)
    base = (root / "startup" / "sitecustomize.py").resolve(strict=True)
    if not base.is_relative_to(root) or not base.is_file():
        raise RuntimeError("precision-pair startup hook is missing or escaped its root")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    runpy.run_path(str(base))
    return base


def _gfx950_architecture(activation) -> str | None:
    device = getattr(activation, "device", None)
    if device is None:
        return None
    torch = importlib.import_module("torch")
    properties = torch.cuda.get_device_properties(device)
    return str(getattr(properties, "gcnArchName", "")) or None


def _wrapper_source_path(public_gemm) -> Path:
    # Prefer the real AITER public Python wrapper module over a proxy's generic
    # ``__call__`` implementation. The adapter itself still wraps ATOM's exact
    # linear binding, and installation below requires the expected public alias.
    for name in (
        "aiter.ops.triton.gemm.basic.gemm_afp4wfp4",
        "aiter.ops.triton.gemm_afp4wfp4",
    ):
        module = sys.modules.get(name)
        if module is None:
            continue
        wrapper = getattr(module, "gemm_afp4wfp4", None)
        if wrapper is public_gemm:
            module_path = getattr(module, "__file__", None)
            if module_path:
                return Path(module_path).resolve(strict=True)
    raise RuntimeError("ATOM public GEMM binding is not the source-pinned AITER Python wrapper")


def _backend_resolver(public_gemm) -> str:
    # The caller's wrapper source is hash-verified at install. Parse the actual
    # default-backend architecture allowlist instead of inferring from package
    # version or a user-supplied backend environment value.
    wrapper_path = _wrapper_source_path(public_gemm)
    actual = hashlib.sha256(wrapper_path.read_bytes()).hexdigest()
    import mlp_gemm_config_adapter as adapter

    if actual != adapter.SOURCE_PINS["gemm_wrapper"]:
        raise RuntimeError("AITER public GEMM wrapper source drifted before backend resolution")
    module_ast = ast.parse(wrapper_path.read_text(encoding="utf-8"), filename=str(wrapper_path))
    defaults = None
    for node in module_ast.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == "_GLUON_DEFAULT_ARCHS" for target in targets):
                defaults = ast.literal_eval(node.value)
                break
    if not isinstance(defaults, (tuple, list)) or any(not isinstance(value, str) for value in defaults):
        raise RuntimeError("pinned AITER wrapper has no statically verifiable Gluon default list")
    return "gluon" if "gfx950" in defaults else "triton"


def _install_adapter_now(module, receipt_dir: Path) -> bool:
    if getattr(sys, _HANDLE_MARKER, None) is not None:
        return True
    with _IMPORT_LOCK:
        if getattr(sys, _HANDLE_MARKER, None) is not None:
            return True
        if getattr(sys, _FAILURE_MARKER, False):
            return False
        # quant_main.install() is called from ATOM's custom linear loader. Its
        # import callbacks can run after _INSTALLED flips true but before the
        # wrapped install returns. Do not inspect or mutate linear in that
        # interval; its spec remains _initializing until the outer loader exits.
        if getattr(module, _NATIVE_INSTALL_ACTIVE_MARKER, False):
            return False
        if getattr(module, "_INSTALLED", False) is not True:
            return False
        linear = sys.modules.get("atom.model_ops.linear")
        if linear is None or getattr(getattr(linear, "__spec__", None), "_initializing", False):
            return False
        if getattr(sys, _INSTALLING_MARKER, False):
            return False
        setattr(sys, _INSTALLING_MARKER, True)
        handle = None
        try:
            _wrapper_source_path(linear.gemm_afp4wfp4)
            import mlp_gemm_config_adapter as adapter

            handle = adapter.install_native_gemm_config_adapter(
                module,
                linear,
                backend_resolver=_backend_resolver,
                architecture_resolver=_gfx950_architecture,
            )
            if handle is None:
                raise RuntimeError("candidate quant_main install completed while adapter opt-in was disabled")
            handle.write_receipt(receipt_dir / f"worker-{os.getpid()}.json")
            setattr(sys, _HANDLE_MARKER, handle)
            _append_marker(
                receipt_dir,
                {
                    "event": "mlp_config_adapter_installed",
                    "pid": os.getpid(),
                    "quant_main_module": _TARGET,
                    "source_sha256": handle.snapshot()["source_sha256"],
                    "status": "installed",
                },
            )
            _restore_import_watch()
            return True
        except BaseException as error:
            if handle is not None:
                try:
                    handle.close()
                except Exception as close_error:
                    try:
                        error.add_note(
                            "MLP adapter rollback failed: "
                            f"{type(close_error).__name__}: {close_error}"
                        )
                    except Exception:
                        pass
            if handle is not None and getattr(sys, _HANDLE_MARKER, None) is handle:
                delattr(sys, _HANDLE_MARKER)
            _record_failure(receipt_dir, "adapter_install", error)
            raise
        finally:
            setattr(sys, _INSTALLING_MARKER, False)


def _try_install_adapter(receipt_dir: Path) -> None:
    module = sys.modules.get(_TARGET)
    if module is None or getattr(getattr(module, "__spec__", None), "_initializing", False):
        return
    if getattr(sys, _HANDLE_MARKER, None) is not None or getattr(sys, _FAILURE_MARKER, False):
        return
    if getattr(module, _NATIVE_INSTALL_ACTIVE_MARKER, False):
        return
    if getattr(module, "_INSTALLED", False) is True:
        _install_adapter_now(module, receipt_dir)
        return
    original_install = getattr(module, "install", None)
    if not callable(original_install) or getattr(original_install, _INSTALL_METHOD_MARKER, False):
        return

    @functools.wraps(original_install)
    def install_then_adapt(*args, **kwargs):
        setattr(module, _NATIVE_INSTALL_ACTIVE_MARKER, True)
        try:
            result = original_install(*args, **kwargs)
        except BaseException as error:
            _record_failure(receipt_dir, "native_quant_main_install", error)
            raise
        finally:
            setattr(module, _NATIVE_INSTALL_ACTIVE_MARKER, False)
        if getattr(module, "_INSTALLED", False) is True:
            _install_adapter_now(module, receipt_dir)
        return result

    setattr(install_then_adapt, _INSTALL_METHOD_MARKER, True)
    module.install = install_then_adapt


def _install_import_watch(receipt_dir: Path) -> None:
    global _ORIGINAL_IMPORT
    current = builtins.__import__
    if getattr(current, _IMPORT_WRAPPER_MARKER, False):
        return
    _ORIGINAL_IMPORT = current

    def observed_import(name, globals=None, locals=None, fromlist=(), level=0):
        result = _ORIGINAL_IMPORT(name, globals, locals, fromlist, level)
        try:
            _try_install_adapter(receipt_dir)
        except BaseException:
            # The failure receipt is already durable. Remove the hook so the
            # caller can import logging/traceback helpers while unwinding.
            _restore_import_watch()
            raise
        return result

    setattr(observed_import, _IMPORT_WRAPPER_MARKER, True)
    builtins.__import__ = observed_import


def _install() -> None:
    if getattr(sys, _STARTUP_MARKER, False):
        return
    receipt_dir_text = os.environ.get(_RECEIPT_DIR_ENV)
    if not receipt_dir_text:
        raise RuntimeError(f"{_RECEIPT_DIR_ENV} is required for per-worker MLP adapter receipts")
    receipt_dir = Path(receipt_dir_text)
    receipt_dir.mkdir(parents=True, exist_ok=True)
    adapter_root = Path(__file__).resolve().parent.parent
    if str(adapter_root) not in sys.path:
        sys.path.insert(0, str(adapter_root))
    if os.environ.get(_ASM_ENV) != "0":
        raise RuntimeError(f"{_ASM_ENV} must be exactly 0 during the native MLP config experiment")

    base_startup = _chain_precision_pair_startup()
    import mlp_gemm_config_adapter as adapter
    register_at_fork = getattr(os, "register_at_fork", None)
    if callable(register_at_fork):
        register_at_fork(after_in_child=_after_fork_child)

    enabled = os.environ.get(_OPT_IN_ENV) == "1"
    if enabled:
        _install_import_watch(receipt_dir)
        _try_install_adapter(receipt_dir)
        _append_marker(
            receipt_dir,
            {
                "event": "mlp_config_adapter_import_watch_installed",
                "pid": os.getpid(),
                "target_module": _TARGET,
                "base_startup": str(base_startup),
                "status": "watching",
            },
        )
    else:
        disabled_reason = "opt-in environment variable is not exactly '1'"

        def write_disabled_worker_snapshot():
            disabled = adapter.disabled_receipt(disabled_reason)
            disabled["base_startup"] = str(base_startup)
            _write_worker_snapshot(receipt_dir, disabled)

        write_disabled_worker_snapshot()
        if callable(register_at_fork):
            register_at_fork(after_in_child=write_disabled_worker_snapshot)
        _append_marker(
            receipt_dir,
            {
                "event": "mlp_config_adapter_disabled",
                "pid": os.getpid(),
                "base_startup": str(base_startup),
                "status": "disabled",
            },
        )
    setattr(sys, _STARTUP_MARKER, True)


_install()
