"""Opt-in, source-pinned dispatch of measured decode configs to native MXFP4 GEMM.

This module only adapts the native ``_gemm_2d`` call to the public AITER GEMM
``config`` argument. It does not alter quantization, kernel code, or defaults.
"""

from __future__ import annotations

import contextvars
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
from threading import Lock
from typing import Any, Callable, Mapping


OPT_IN_ENV = "NATIVE_MXFP4_MLP_CONFIG_ADAPTER"

# These are the source identities qualified by the Rack65 gfx950 timing run.
# Callers may provide equivalent pins for a deliberately different test fixture.
SOURCE_PINS = {
    "quant_main": "6eb969784d4c2afdffb0aa7e0e45b7a61e92378e659972552b584e7707beda81",
    "linear": "99d9c261494c29fb993243588bbd2704447e2d246dba9cedea66e2a4e653f468",
    "gemm_wrapper": "75fd73916cb577d5d230a5a5514a503b2ed4481f0986fec0b900f1722e4209a8",
}

# Candidate rows are restricted to the measured gate_up_proj shape on gfx950.
CANDIDATE_CONFIGS = {
    1: {
        "BLOCK_SIZE_K": 1024,
        "BLOCK_SIZE_M": 32,
        "BLOCK_SIZE_N": 32,
        "GROUP_SIZE_M": 4,
        "NUM_KSPLIT": 1,
        "cache_modifier": ".cg",
        "matrix_instr_nonkdim": 16,
        "num_stages": 3,
        "num_warps": 4,
        "waves_per_eu": 1,
    },
    8: {
        "BLOCK_SIZE_K": 1024,
        "BLOCK_SIZE_M": 32,
        "BLOCK_SIZE_N": 32,
        "GROUP_SIZE_M": 4,
        "NUM_KSPLIT": 1,
        "cache_modifier": ".cg",
        "matrix_instr_nonkdim": 16,
        "num_stages": 3,
        "num_warps": 4,
        "waves_per_eu": 1,
    },
    32: {
        "BLOCK_SIZE_K": 512,
        "BLOCK_SIZE_M": 32,
        "BLOCK_SIZE_N": 32,
        "GROUP_SIZE_M": 1,
        "NUM_KSPLIT": 1,
        "cache_modifier": None,
        "matrix_instr_nonkdim": 16,
        "num_stages": 2,
        "num_warps": 4,
        "waves_per_eu": 2,
    },
    64: {
        "BLOCK_SIZE_K": 512,
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 64,
        "GROUP_SIZE_M": 1,
        "NUM_KSPLIT": 1,
        "cache_modifier": None,
        "matrix_instr_nonkdim": 16,
        "num_stages": 3,
        "num_warps": 4,
        "waves_per_eu": 1,
    },
}

CONFIG_EVIDENCE_SHA256 = {
    1: "6f352b06537f622ab3f670ddb49c65733ae2e8d8c2dcfd13021925b97e16ac01",
    8: "861e191c562db3e59327b2c56755643b2eb76e465b2acce542c59fcc887b1952",
    32: "e76ec03f0df4d1c3feeec7c442138b36b6e1ee0f4575d543a3905b17ff9253a8",
    64: "aad20561e7dc6ddcdb7768a9a9f20febcc5dfd34b89ff02b30d51541fc5edf43",
}


class AdapterUnavailable(RuntimeError):
    """Raised when the opt-in adapter cannot prove its source contract."""


_NATIVE_CALL_CONTEXT: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "native_mxfp4_mlp_config_adapter_m", default=None
)


def config_sha256(config: Mapping[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def disabled_receipt(reason: str) -> dict[str, Any]:
    """Build a per-worker baseline receipt without patching either callsite."""
    return {
        "schema": "native-mxfp4-mlp-config-adapter-dispatch.v1",
        "status": "disabled",
        "enabled": False,
        "pid": os.getpid(),
        "opt_in_env": OPT_IN_ENV,
        "disabled_reason": reason,
        "arch_receipt": {"status": "not_checked", "architecture": None, "backend": None},
        "source_sha256": {},
        "candidate_dispatches_by_m": {
            str(m): {
                "count": 0,
                "selected_config_sha256": config_sha256(CANDIDATE_CONFIGS[m]),
                "config_evidence_sha256": CONFIG_EVIDENCE_SHA256[m],
                "gemm_wrapper_sha256": None,
            }
            for m in sorted(CANDIDATE_CONFIGS)
        },
        "count_semantics": "successful_public_python_dispatch_calls; graph replays are not counted",
    }


def _sha256_path(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise AdapterUnavailable(f"cannot read pinned source file: {path}") from exc


def _module_path(module: Any, label: str) -> Path:
    value = getattr(module, "__file__", None)
    if not value:
        raise AdapterUnavailable(f"{label} has no source file")
    return Path(value).resolve()


def _callable_source_path(function: Any) -> Path:
    try:
        source = inspect.getsourcefile(function)
    except (TypeError, OSError):
        source = None
    if source is None and not inspect.isfunction(function) and not inspect.ismethod(function):
        call_method = getattr(type(function), "__call__", None)
        if call_method is not None:
            source = inspect.getsourcefile(call_method)
    if source is None:
        code = getattr(function, "__code__", None)
        source = getattr(code, "co_filename", None)
    if not source:
        raise AdapterUnavailable("public GEMM callable has no inspectable source file")
    return Path(source).resolve()


def _source_hashes(quant_main: Any, linear: Any) -> dict[str, str]:
    public_gemm = getattr(linear, "gemm_afp4wfp4", None)
    if public_gemm is None:
        raise AdapterUnavailable("public gemm_afp4wfp4 binding is unavailable")
    wrapper_path = None
    # The AITER export is lazy/backward-compatible. When its real module is
    # already loaded, bind provenance to that module file rather than a proxy's
    # generic __call__ implementation.
    for name in (
        "aiter.ops.triton.gemm.basic.gemm_afp4wfp4",
        "aiter.ops.triton.gemm_afp4wfp4",
    ):
        module = sys.modules.get(name)
        if module is not None and getattr(module, "gemm_afp4wfp4", None) is public_gemm:
            value = getattr(module, "__file__", None)
            if value:
                wrapper_path = Path(value).resolve()
                break
    if wrapper_path is None:
        wrapper_path = _callable_source_path(public_gemm)
    return {
        "quant_main": _sha256_path(_module_path(quant_main, "quant_main")),
        "linear": _sha256_path(_module_path(linear, "linear")),
        "gemm_wrapper": _sha256_path(wrapper_path),
    }


def _matches_layer(layer: Any, activation: Any, output_dtype: Any) -> int | None:
    prefix = getattr(layer, "prefix", None)
    if not isinstance(prefix, str) or not prefix.endswith(".mlp.gate_up_proj"):
        return None
    if getattr(layer, "mxfp4_2d", False) is not True:
        return None
    if getattr(layer, "output_size", None) != 24576 or getattr(layer, "input_size", None) != 4096:
        return None
    if str(getattr(activation, "dtype", None)) != "torch.bfloat16":
        return None
    if str(output_dtype) != "torch.bfloat16":
        return None
    if getattr(activation, "ndim", None) != 2:
        return None
    shape = getattr(activation, "shape", ())
    if len(shape) != 2 or shape[1] != 4096:
        return None
    m = int(shape[0])
    return m if m in CANDIDATE_CONFIGS else None


class AdapterHandle:
    def __init__(self, quant_main, linear, original_native, original_gemm, source_hashes, receipt_dir):
        self._quant_main = quant_main
        self._linear = linear
        self._original_native = original_native
        self._original_gemm = original_gemm
        self._source_hashes = dict(source_hashes)
        self._receipt_dir = Path(receipt_dir) if receipt_dir else None
        self._counts = {m: 0 for m in CANDIDATE_CONFIGS}
        self._arch_receipt: dict[str, Any] = {
            "status": "pending",
            "architecture": None,
            "backend": None,
            "resolver": "source-pinned adapter callbacks",
        }
        self._lock = Lock()
        self._owner_pid = os.getpid()
        self._installed = True
        register_at_fork = getattr(os, "register_at_fork", None)
        if callable(register_at_fork):
            register_at_fork(after_in_child=self._after_fork_child)

    def _after_fork_child(self) -> None:
        # A child must own a fresh counter file. Recreate the lock because its
        # parent may have forked while another thread held the inherited lock.
        self._lock = Lock()
        self._owner_pid = os.getpid()
        self._counts = {m: 0 for m in CANDIDATE_CONFIGS}
        self._arch_receipt = {
            "status": "pending",
            "architecture": None,
            "backend": None,
            "resolver": "source-pinned adapter callbacks",
        }
        _NATIVE_CALL_CONTEXT.set(None)
        if self._receipt_dir is not None:
            self._write_atomic(self._worker_receipt_path(), self._snapshot_locked())

    def _ensure_process_owner(self) -> None:
        if self._owner_pid != os.getpid():
            self._after_fork_child()

    def _record_success(self, m: int, architecture: str, backend: str) -> None:
        self._ensure_process_owner()
        with self._lock:
            self._counts[m] += 1
            self._arch_receipt = {
                "status": "verified",
                "architecture": architecture.split(":", 1)[0],
                "raw_gcn_arch_name": architecture,
                "backend": backend.lower(),
                "resolver": "torch.cuda.get_device_properties(x.device).gcnArchName plus pinned AITER backend rule",
            }
            receipt = self._snapshot_locked()
        if self._receipt_dir is not None:
            self._write_atomic(self._worker_receipt_path(), receipt)

    def _worker_receipt_path(self) -> Path:
        return self._receipt_dir / f"worker-{os.getpid()}.json"

    @staticmethod
    def _write_atomic(path: Path, receipt: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
        temporary.write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, path)

    def _snapshot_locked(self) -> dict[str, Any]:
        rows = {
            str(m): {
                "count": self._counts[m],
                "selected_config_sha256": config_sha256(CANDIDATE_CONFIGS[m]),
                "config_evidence_sha256": CONFIG_EVIDENCE_SHA256[m],
                "gemm_wrapper_sha256": self._source_hashes["gemm_wrapper"],
            }
            for m in sorted(CANDIDATE_CONFIGS)
        }
        return {
            "schema": "native-mxfp4-mlp-config-adapter-dispatch.v1",
            "status": "installed",
            "enabled": True,
            "pid": os.getpid(),
            "opt_in_env": OPT_IN_ENV,
            "arch_receipt": dict(self._arch_receipt),
            "source_sha256": dict(self._source_hashes),
            "candidate_dispatches_by_m": rows,
            "count_semantics": "successful_public_python_dispatch_calls; graph replays are not counted",
        }

    def snapshot(self) -> dict[str, Any]:
        self._ensure_process_owner()
        with self._lock:
            return self._snapshot_locked()

    def write_receipt(self, path: str | os.PathLike[str]) -> None:
        self._ensure_process_owner()
        destination = Path(path)
        self._write_atomic(destination, self.snapshot())

    def close(self) -> None:
        """Restore the native callsite if it is still owned by this handle."""
        if not self._installed:
            return
        if getattr(self._quant_main, "_gemm_2d", None) is self._native_wrapper:
            self._quant_main._gemm_2d = self._original_native
        self._installed = False


class _LinearGemmProxy:
    """Per-call linear view overriding only the public MXFP4 GEMM callable."""

    __slots__ = ("_linear", "gemm_afp4wfp4")

    def __init__(self, linear: Any, gemm: Callable[..., Any]) -> None:
        self._linear = linear
        self.gemm_afp4wfp4 = gemm

    def __getattr__(self, name: str) -> Any:
        return getattr(self._linear, name)


def install_native_gemm_config_adapter(
    quant_main: Any,
    linear: Any,
    *,
    backend_resolver: Callable[[Any], str | None] | None = None,
    architecture_resolver: Callable[[Any], str | None] | None = None,
    source_pins: Mapping[str, str] | None = None,
) -> AdapterHandle | None:
    """Install the adapter only when its dedicated opt-in variable is exactly ``1``.

    A supplied ``backend_resolver`` must implement the source-pinned AITER runtime
    backend policy. A supplied ``architecture_resolver`` must resolve the packed
    activation to ``gfx950``. Without both, no measured candidate is injected.
    """
    if os.environ.get(OPT_IN_ENV) != "1":
        return None
    original_native = getattr(quant_main, "_gemm_2d", None)
    original_gemm = getattr(linear, "gemm_afp4wfp4", None)
    if not callable(original_native) or not callable(original_gemm):
        raise AdapterUnavailable("native MXFP4 or public AITER GEMM binding is unavailable")
    expected = dict(source_pins or SOURCE_PINS)
    if set(expected) != {"quant_main", "linear", "gemm_wrapper"}:
        raise AdapterUnavailable("source_pins must include quant_main, linear, and gemm_wrapper")
    observed = _source_hashes(quant_main, linear)
    mismatches = [name for name in expected if observed[name] != expected[name]]
    if mismatches:
        raise AdapterUnavailable(f"source pin mismatch: {', '.join(sorted(mismatches))}")
    if getattr(original_native, "__mlp_config_adapter__", False):
        raise AdapterUnavailable("native MXFP4 GEMM adapter is already installed")

    handle = AdapterHandle(
        quant_main,
        linear,
        original_native,
        original_gemm,
        observed,
        os.environ.get("NATIVE_MXFP4_MLP_CONFIG_RECEIPT_DIR"),
    )

    def public_gemm_wrapper(*args, **kwargs):
        m = _NATIVE_CALL_CONTEXT.get()
        if m is None or m not in CANDIDATE_CONFIGS:
            return original_gemm(*args, **kwargs)

        args_list = list(args)
        config_is_positional = len(args_list) > 6
        config = args_list[6] if config_is_positional else kwargs.get("config")
        if config is not None:
            return original_gemm(*args, **kwargs)

        backend_is_positional = len(args_list) > 8
        backend = args_list[8] if backend_is_positional else kwargs.get("backend")
        activation = args_list[0] if args_list else kwargs.get("x")
        if architecture_resolver is None:
            return original_gemm(*args, **kwargs)
        resolved_arch = architecture_resolver(activation)
        if not isinstance(resolved_arch, str) or resolved_arch.split(":", 1)[0] != "gfx950":
            return original_gemm(*args, **kwargs)
        if backend is None:
            if backend_resolver is None:
                return original_gemm(*args, **kwargs)
            resolved_backend = backend_resolver(original_gemm)
        else:
            resolved_backend = backend
        if not isinstance(resolved_backend, str) or resolved_backend.lower() != "triton":
            return original_gemm(*args, **kwargs)

        selected_config = dict(CANDIDATE_CONFIGS[m])
        if config_is_positional:
            args_list[6] = selected_config
            call_args = tuple(args_list)
            call_kwargs = kwargs
        else:
            call_args = args
            call_kwargs = dict(kwargs)
            call_kwargs["config"] = selected_config
        result = original_gemm(*call_args, **call_kwargs)
        handle._record_success(m, resolved_arch, str(resolved_backend))
        return result

    def native_gemm_wrapper(*args, **kwargs):
        if len(args) >= 5:
            layer, activation, output_dtype = args[1], args[2], args[4]
        else:
            layer = kwargs.get("layer")
            activation = kwargs.get("x")
            output_dtype = kwargs.get("otype")
        m = _matches_layer(layer, activation, output_dtype)
        token = _NATIVE_CALL_CONTEXT.set(m)
        try:
            if m is None:
                return original_native(*args, **kwargs)
            call_args = list(args)
            call_kwargs = kwargs
            if call_args:
                call_args[0] = linear_proxy
            else:
                call_kwargs = dict(kwargs)
                call_kwargs["linear"] = linear_proxy
            return original_native(*call_args, **call_kwargs)
        finally:
            _NATIVE_CALL_CONTEXT.reset(token)

    native_gemm_wrapper.__mlp_config_adapter__ = True
    handle._gemm_wrapper = public_gemm_wrapper
    handle._native_wrapper = native_gemm_wrapper
    linear_proxy = _LinearGemmProxy(linear, public_gemm_wrapper)
    try:
        quant_main._gemm_2d = native_gemm_wrapper
    except Exception:
        if getattr(quant_main, "_gemm_2d", None) is native_gemm_wrapper:
            quant_main._gemm_2d = original_native
        handle._installed = False
        raise
    return handle
