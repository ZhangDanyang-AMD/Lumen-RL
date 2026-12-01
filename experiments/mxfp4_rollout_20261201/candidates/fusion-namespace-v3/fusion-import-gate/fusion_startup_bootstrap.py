"""Opt-in M64 fusion bootstrap for the approved precision-pair startup chain.

The caller must first execute the approved native precision-pair startup, which
chains the pinned Lumen-RL ``sitecustomize.py`` and registers its
``_AtomPatchFinder``. This module deliberately triggers installation by
importing ``atom.model_ops.linear`` before any Qwen3 import. The finder then
executes the frozen candidate installer while Qwen3 is not partially imported.

This module does not call ``quant_main.install()`` itself and never launches a
GPU kernel. It writes one process-local receipt after verifying the exact
candidate and pinned ATOM source files.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any


_BOOT_MARKER = "_lumen_m64_fusion_startup_receipt_v1"
_TRUE = frozenset(("1", "true", "yes", "on"))
_CANDIDATE_SHA256 = "81ac7e92ec19a7a37340a1852e1107ce86403687ea6143df92dfc7452bff4fb3"
_SOURCE_SHA256 = {
    "atom.models.qwen3": "5aaba20b2b9dea9261de28bd03ff888fe37c93ecff35b95f6efa8e77d204e16c",
    "atom.model_ops.layernorm": "60aebc3caa83a6496260fe168f69f833ccd62c8d0d3b523c1ea1cd8f3a21a72c",
    "atom.model_ops.linear": "99d9c261494c29fb993243588bbd2704447e2d246dba9cedea66e2a4e653f468",
}
_REQUIRED_ENV = {
    "LUMEN_ATOM_RL_PATCH": "1",
    "LUMEN_ATOM_MXFP4_2D": "1",
    "LUMEN_ATOM_MXFP4_2D_PREQUANTIZED": "1",
    "LUMEN_ATOM_MXFP4_2D_FUSED_RMS_M64": "1",
    "ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM": "1",
    "ATOM_USE_MODEL_SENSITIVE_RMSNORM": "1",
}
_PINNED_SOURCE_MODULES = {
    "atom.models.qwen3": "5aaba20b2b9dea9261de28bd03ff888fe37c93ecff35b95f6efa8e77d204e16c",
    "atom.model_ops.layernorm": "60aebc3caa83a6496260fe168f69f833ccd62c8d0d3b523c1ea1cd8f3a21a72c",
    "atom.model_ops.linear": "99d9c261494c29fb993243588bbd2704447e2d246dba9cedea66e2a4e653f468",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _module_file(module: Any, name: str) -> Path:
    value = getattr(module, "__file__", None)
    if not value:
        raise RuntimeError(f"imported module {name} has no source file")
    path = Path(value).resolve(strict=True)
    if not path.is_file():
        raise RuntimeError(f"imported module {name} is not a regular source file")
    return path


def _verify_source_pin_manifest() -> dict[str, str]:
    """Hash every path in the supplied map before importing ATOM/AITER modules."""
    manifest_value = os.environ.get("M64_FUSION_SOURCE_PINS")
    if not manifest_value:
        raise RuntimeError("M64_FUSION_SOURCE_PINS is required")
    manifest_path = Path(manifest_value).resolve(strict=True)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise RuntimeError("M64_FUSION_SOURCE_PINS must be a non-empty path-to-SHA256 map")
    verified: dict[str, str] = {}
    for path_text, expected in payload.items():
        if not isinstance(path_text, str) or not isinstance(expected, str):
            raise RuntimeError("source pin entries must map path strings to SHA-256 strings")
        if len(expected) != 64 or any(ch not in "0123456789abcdef" for ch in expected):
            raise RuntimeError(f"invalid source SHA-256 for {path_text}")
        path = Path(path_text)
        if not path.is_absolute():
            raise RuntimeError(f"source pin path must be absolute: {path_text}")
        actual = _sha256(path.resolve(strict=True))
        if actual != expected:
            raise RuntimeError(f"source pin mismatch for {path}: {actual} != {expected}")
        verified[str(path.resolve(strict=True))] = actual

    # These hashes bind the code the hook will call. The broader manifest can
    # pin rl_boot/rl_compat and AITER's public wrappers as well.
    for label, expected in {
        "quant_main.py": _CANDIDATE_SHA256,
        **{name.rsplit(".", 1)[-1] + ".py": digest for name, digest in _PINNED_SOURCE_MODULES.items()},
    }.items():
        matches = [value for path, value in verified.items() if Path(path).name == label]
        if not matches or any(value != expected for value in matches):
            raise RuntimeError(f"source pin manifest lacks the pinned {label}")
    return verified


def _startup_hook_receipts(verified_pins: dict[str, str]) -> dict[str, dict[str, str]]:
    """Bind the approved precision-pair and Lumen bootstrap paths to receipts."""
    env_to_key = {
        "LUMEN_ATOM_NATIVE_CALLER_BASE_SITECUSTOMIZE": "precision_pair_base_sitecustomize",
        "LUMEN_ATOM_RL_PATCH_BOOT_SITE": "lumen_rl_sitecustomize",
    }
    result: dict[str, dict[str, str]] = {}
    for env_name, receipt_key in env_to_key.items():
        path_value = os.environ.get(env_name)
        if not path_value:
            raise RuntimeError(f"approved startup path environment is required: {env_name}")
        path = Path(path_value).resolve(strict=True)
        digest = verified_pins.get(str(path))
        if digest is None:
            raise RuntimeError(f"startup hook is absent from source pin manifest: {path}")
        result[receipt_key] = {"path": str(path), "sha256": digest}
    return result


def _write_receipt(receipt_dir: Path, receipt: dict[str, Any]) -> Path:
    receipt_dir.mkdir(parents=True, exist_ok=True)
    destination = receipt_dir / f"m64-fusion-startup-{os.getpid()}.json"
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=receipt_dir
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(receipt, stream, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return destination


def _cuda_initialized() -> bool | None:
    """Read the non-probing PyTorch flag; never call availability/device APIs."""
    torch_module = sys.modules.get("torch")
    if torch_module is None:
        return None
    try:
        return bool(torch_module.cuda.is_initialized())
    except (AttributeError, RuntimeError):
        return None


def _startup_mode() -> tuple[str, str]:
    """Return normalized mode and exact externally declared run mode."""
    run_mode = os.environ.get("M64_FUSION_RUN_MODE", "")
    token = run_mode.strip().lower()
    if token in ("fusion", "verify"):
        return "fusion", run_mode
    if token == "baseline":
        return "baseline", run_mode
    raise RuntimeError("M64_FUSION_RUN_MODE must be baseline, fusion, or verify")


def install_after_precision_pair_startup() -> dict[str, Any]:
    """Run after approved native startup; return this process's startup receipt.

    Raises on every missing hook, source mismatch, disabled env flag, or
    incomplete candidate installation. Callers should not catch these errors;
    Python can suppress ``sitecustomize`` exceptions, so the application entry
    point must additionally call :func:`import_gate.require_current_process`.
    """
    previous = getattr(sys, _BOOT_MARKER, None)
    if (
        isinstance(previous, dict)
        and previous.get("pid") == os.getpid()
    ):
        if previous.get("ok") is True:
            return previous
        raise RuntimeError(
            "M64 fusion startup already failed in this process; refusing same-PID retry"
        )

    receipt_dir_value = os.environ.get("LUMEN_M64_FUSION_RECEIPT_DIR")
    try:
        mode, run_mode = _startup_mode()
    except RuntimeError as exc:
        mode, run_mode = "invalid", os.environ.get("M64_FUSION_RUN_MODE", "")
    receipt: dict[str, Any] = {
        "schema": "lumen-m64-fusion-startup-v1",
        "pid": os.getpid(),
        "mode": mode,
        "run_mode": run_mode,
        "ok": False,
        "candidate_sha256": None,
        "sources": {},
        "cuda_initialized_before": _cuda_initialized(),
        "cuda_initialized_after": None,
        "installation_trigger": "import atom.model_ops.linear through Lumen _AtomPatchFinder",
    }
    try:
        if mode not in ("fusion", "baseline"):
            raise RuntimeError("M64_FUSION_RUN_MODE must select fusion/candidate or baseline/reference")
        if not receipt_dir_value:
            raise RuntimeError("LUMEN_M64_FUSION_RECEIPT_DIR is required")
        verified_pins = _verify_source_pin_manifest()
        startup_hooks = _startup_hook_receipts(verified_pins)
        receipt["source_pin_manifest"] = str(
            Path(os.environ["M64_FUSION_SOURCE_PINS"]).resolve(strict=True)
        )
        receipt["verified_source_pins"] = verified_pins
        receipt["startup_hooks"] = startup_hooks
        if os.environ.get("LUMEN_ATOM_RL_PATCH", "0").strip().lower() != "1":
            raise RuntimeError("LUMEN_ATOM_RL_PATCH must be 1")
        if mode == "fusion":
            for name, expected in _REQUIRED_ENV.items():
                if os.environ.get(name, "0").strip().lower() != expected:
                    raise RuntimeError(f"{name} must be {expected} for M64 fusion startup")
        else:
            for name in (
                "LUMEN_ATOM_MXFP4_2D",
                "ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM",
            ):
                if os.environ.get(name, "0").strip().lower() != "1":
                    raise RuntimeError(f"baseline must keep {name}=1")
            if os.environ.get("LUMEN_ATOM_MXFP4_2D_PREQUANTIZED", "0").strip().lower() != "0":
                raise RuntimeError("baseline must disable prequantized GEMM inputs")
            if os.environ.get("LUMEN_ATOM_MXFP4_2D_FUSED_RMS_M64", "0").strip().lower() in _TRUE:
                raise RuntimeError("baseline startup must disable the M64 fusion flag")
            if os.environ.get("ATOM_USE_MODEL_SENSITIVE_RMSNORM", "0").strip().lower() != "1":
                raise RuntimeError("baseline must retain FINAL model-sensitive RMSNorm mode")
        if not any(type(finder).__name__ == "_AtomPatchFinder" for finder in sys.meta_path):
            raise RuntimeError("approved Lumen-RL _AtomPatchFinder is not installed")

        # The candidate module has a standard-library-only top level. Pin it
        # before the ATOM import which triggers its installer.
        quant_main = importlib.import_module(
            "lumenrl.engine.inference.atom_patch.quant_main"
        )
        candidate_path = _module_file(quant_main, "quant_main")
        candidate_digest = _sha256(candidate_path)
        receipt["candidate_path"] = str(candidate_path)
        receipt["candidate_sha256"] = candidate_digest
        if candidate_digest != _CANDIDATE_SHA256:
            raise RuntimeError(
                f"candidate quant_main SHA-256 mismatch: {candidate_digest} != {_CANDIDATE_SHA256}"
            )
        if verified_pins.get(str(candidate_path)) != candidate_digest:
            raise RuntimeError("imported quant_main path is absent from the source pin manifest")
        # This ordering prevents qwen3.py -> linear -> installer -> partially
        # initialized qwen3.py. Do not replace this with a direct install().
        linear_module = importlib.import_module("atom.model_ops.linear")
        mx_enabled = os.environ.get("LUMEN_ATOM_MXFP4_2D", "0").strip().lower() in _TRUE
        quant_installed = bool(getattr(quant_main, "_INSTALLED", False))
        if mx_enabled and not quant_installed:
            raise RuntimeError("linear import did not install the pinned candidate")
        qwen3_module = importlib.import_module("atom.models.qwen3")
        layernorm_module = importlib.import_module("atom.model_ops.layernorm")
        try:
            effective_model_sensitive = int(
                layernorm_module.envs.ATOM_USE_MODEL_SENSITIVE_RMSNORM
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise RuntimeError("effective ATOM model-sensitive RMSNorm mode is unavailable") from exc
        if effective_model_sensitive != 1:
            raise RuntimeError("effective ATOM model-sensitive RMSNorm mode must be 1")

        qwen_hook_installed = bool(
            getattr(qwen3_module.Qwen3DecoderLayer, "_lumen_m64_fused_installed", False)
        )
        if mode == "fusion" and not qwen_hook_installed:
            raise RuntimeError("Qwen3 M64 fused hooks were not installed")
        if mode == "baseline" and qwen_hook_installed:
            raise RuntimeError("baseline startup unexpectedly installed M64 fused hooks")
        if not callable(qwen3_module.Qwen3MLP.forward):
            raise RuntimeError("Qwen3 MLP forward is unavailable after hook install")
        if not callable(layernorm_module.RMSNorm.forward):
            raise RuntimeError("ATOM RMSNorm forward is unavailable after hook install")
        if not callable(getattr(linear_module, "gemm_afp4wfp4", None)):
            raise RuntimeError("ATOM non-shuffle MXFP4 GEMM is unavailable")

        for name, module in (
            ("atom.models.qwen3", qwen3_module),
            ("atom.model_ops.layernorm", layernorm_module),
            ("atom.model_ops.linear", linear_module),
        ):
            path = _module_file(module, name)
            actual = _sha256(path)
            expected = _SOURCE_SHA256[name]
            receipt["sources"][name] = {"path": str(path), "sha256": actual}
            if actual != expected:
                raise RuntimeError(f"pinned source SHA-256 mismatch for {name}: {actual}")
            if verified_pins.get(str(path)) != actual:
                raise RuntimeError(f"imported {name} path is absent from source pin manifest")

        if mode == "fusion":
            fused_wrapper = importlib.import_module(
                "aiter.ops.triton.quant.fused_mxfp4_quant"
            )
            fused_wrapper_path = _module_file(
                fused_wrapper, "fused RMSNorm wrapper"
            )
            if verified_pins.get(str(fused_wrapper_path)) is None:
                raise RuntimeError("imported fused RMSNorm wrapper path is absent from source pin manifest")
            fused_op = getattr(fused_wrapper, "fused_rms_mxfp4_quant", None)
            if not callable(fused_op):
                raise RuntimeError("public fused_rms_mxfp4_quant is not callable")
            try:
                parameters = inspect.signature(fused_op).parameters
            except (TypeError, ValueError) as exc:
                raise RuntimeError("public fused RMSNorm wrapper has no inspectable signature") from exc
            for parameter in ("model_sensitive_rmsnorm", "transpose_scale"):
                if parameter not in parameters:
                    raise RuntimeError(f"public fused RMSNorm wrapper lacks {parameter}")
            receipt["fused_wrapper"] = {
                "path": str(fused_wrapper_path),
                "signature_parameters": sorted(parameters),
            }

        receipt["ok"] = True
        receipt["cuda_initialized_after"] = _cuda_initialized()
        receipt["qwen3_hook_installed"] = qwen_hook_installed
        receipt["quant_installed"] = quant_installed
        receipt["model_sensitive_rmsnorm"] = effective_model_sensitive
        receipt["receipt_path"] = str(
            Path(receipt_dir_value) / f"m64-fusion-startup-{os.getpid()}.json"
        )
        _write_receipt(Path(receipt_dir_value), receipt)
        setattr(sys, _BOOT_MARKER, receipt)
        print(
            f"LUMEN_M64_FUSION_STARTUP_OK pid={os.getpid()} "
            f"candidate_sha256={candidate_digest} receipt={receipt['receipt_path']}",
            file=sys.stderr,
            flush=True,
        )
        return receipt
    except BaseException as exc:
        receipt["ok"] = False
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        receipt["cuda_initialized_after"] = _cuda_initialized()
        if receipt_dir_value:
            try:
                receipt["receipt_path"] = str(
                    _write_receipt(Path(receipt_dir_value), receipt)
                )
            except BaseException as receipt_exc:
                receipt["receipt_write_error"] = (
                    f"{type(receipt_exc).__name__}: {receipt_exc}"
                )
        setattr(sys, _BOOT_MARKER, receipt)
        raise


def attest_inherited_process() -> dict[str, Any]:
    """Re-attest a fork child that inherited fully installed parent modules.

    This path is intentionally narrower than a fresh bootstrap: it requires a
    successful in-memory parent marker whose PID is the direct parent, verifies
    every pinned source again, and checks already-imported module/hook state. It
    does not import ATOM, install patches, create tensors, or call CUDA device
    APIs. A child created with spawn should run the ordinary startup bootstrap.
    """
    previous = getattr(sys, _BOOT_MARKER, None)
    if not isinstance(previous, dict) or previous.get("ok") is not True:
        raise RuntimeError("fork child has no successful inherited M64 startup marker")
    if previous.get("pid") != os.getppid() or previous.get("pid") == os.getpid():
        raise RuntimeError("inherited M64 startup marker does not belong to direct parent")
    receipt_dir_value = os.environ.get("LUMEN_M64_FUSION_RECEIPT_DIR")
    if not receipt_dir_value:
        raise RuntimeError("LUMEN_M64_FUSION_RECEIPT_DIR is required")
    verified_pins = _verify_source_pin_manifest()
    startup_hooks = _startup_hook_receipts(verified_pins)
    mode = previous.get("mode")
    if mode not in ("fusion", "baseline"):
        raise RuntimeError("inherited startup marker has unsupported mode")
    current_mode, run_mode = _startup_mode()
    if current_mode != mode or run_mode != previous.get("run_mode"):
        raise RuntimeError("fork child run mode differs from its parent startup receipt")
    for name, expected in {
        "LUMEN_ATOM_RL_PATCH": "1",
        "ATOM_USE_MODEL_SENSITIVE_RMSNORM": "1",
    }.items():
        if os.environ.get(name, "0").strip().lower() != expected:
            raise RuntimeError(f"fork child environment changed {name}")
    if mode == "fusion":
        for name in (
            "LUMEN_ATOM_MXFP4_2D",
            "LUMEN_ATOM_MXFP4_2D_PREQUANTIZED",
            "LUMEN_ATOM_MXFP4_2D_FUSED_RMS_M64",
            "ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM",
        ):
            if os.environ.get(name, "0").strip().lower() != "1":
                raise RuntimeError(f"fork child fusion environment changed {name}")
    elif os.environ.get("LUMEN_ATOM_MXFP4_2D_FUSED_RMS_M64", "0").strip().lower() in _TRUE:
        raise RuntimeError("fork child baseline environment enables M64 fusion")
    else:
        if os.environ.get("LUMEN_ATOM_MXFP4_2D", "0").strip().lower() != "1":
            raise RuntimeError("fork child baseline must keep LUMEN_ATOM_MXFP4_2D=1")
        if os.environ.get("ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM", "0").strip().lower() != "1":
            raise RuntimeError("fork child baseline must keep the non-shuffle MXFP4 GEMM")
        if os.environ.get("LUMEN_ATOM_MXFP4_2D_PREQUANTIZED", "0").strip().lower() != "0":
            raise RuntimeError("fork child baseline must disable prequantized GEMM inputs")
    importlib_modules = {
        "quant_main": sys.modules.get("lumenrl.engine.inference.atom_patch.quant_main"),
        "atom.models.qwen3": sys.modules.get("atom.models.qwen3"),
        "atom.model_ops.layernorm": sys.modules.get("atom.model_ops.layernorm"),
        "atom.model_ops.linear": sys.modules.get("atom.model_ops.linear"),
    }
    if any(module is None for module in importlib_modules.values()):
        raise RuntimeError("fork child lacks inherited candidate/ATOM modules")
    quant_main = importlib_modules["quant_main"]
    qwen3_module = importlib_modules["atom.models.qwen3"]
    quant_installed = bool(getattr(quant_main, "_INSTALLED", False))
    if quant_installed != (previous.get("quant_installed") is True):
        raise RuntimeError("fork child inherited candidate state inconsistent with parent receipt")
    if mode == "fusion" and not quant_installed:
        raise RuntimeError("fork child did not inherit the installed MXFP4 candidate")
    qwen_hook_installed = bool(
        getattr(qwen3_module.Qwen3DecoderLayer, "_lumen_m64_fused_installed", False)
    )
    if (mode == "fusion") != qwen_hook_installed:
        raise RuntimeError("fork child inherited hook state inconsistent with startup mode")
    path_sha: dict[str, str] = {}
    for module_name, module in (
        ("candidate", quant_main),
        ("atom.models.qwen3", qwen3_module),
        ("atom.model_ops.layernorm", importlib_modules["atom.model_ops.layernorm"]),
        ("atom.model_ops.linear", importlib_modules["atom.model_ops.linear"]),
    ):
        path = _module_file(module, module_name)
        digest = _sha256(path)
        if verified_pins.get(str(path)) != digest:
            raise RuntimeError(f"inherited module source is not pinned: {module_name}")
        path_sha[module_name] = digest
    if path_sha["candidate"] != _CANDIDATE_SHA256:
        raise RuntimeError("inherited candidate source pin mismatch")
    for name, expected in _PINNED_SOURCE_MODULES.items():
        if path_sha.get(name) != expected:
            raise RuntimeError(f"inherited ATOM source pin mismatch: {name}")
    layernorm_module = importlib_modules["atom.model_ops.layernorm"]
    try:
        model_sensitive = int(layernorm_module.envs.ATOM_USE_MODEL_SENSITIVE_RMSNORM)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError("fork child lacks the effective model-sensitive RMSNorm mode") from exc
    if model_sensitive != 1:
        raise RuntimeError("fork child effective RMSNorm mode differs from FINAL")
    fused_wrapper_receipt = None
    if mode == "fusion":
        fused_wrapper = sys.modules.get("aiter.ops.triton.quant.fused_mxfp4_quant")
        if fused_wrapper is None:
            raise RuntimeError("fork child did not inherit the public fused-op wrapper")
        fused_op = getattr(fused_wrapper, "fused_rms_mxfp4_quant", None)
        if not callable(fused_op):
            raise RuntimeError("fork child public fused-op wrapper is not callable")
        try:
            parameters = inspect.signature(fused_op).parameters
        except (TypeError, ValueError) as exc:
            raise RuntimeError("fork child public fused-op signature is unavailable") from exc
        if not {"model_sensitive_rmsnorm", "transpose_scale"}.issubset(parameters):
            raise RuntimeError("fork child public fused-op signature contract mismatch")
        fused_path = _module_file(fused_wrapper, "fused RMSNorm wrapper")
        if verified_pins.get(str(fused_path)) != _sha256(fused_path):
            raise RuntimeError("fork child public fused-op wrapper source pin mismatch")
        fused_wrapper_receipt = {
            "path": str(fused_path),
            "signature_parameters": sorted(parameters),
        }
    cuda_flag = _cuda_initialized()
    receipt: dict[str, Any] = {
        "schema": "lumen-m64-fusion-startup-v1",
        "pid": os.getpid(),
        "mode": mode,
        "run_mode": run_mode,
        "ok": True,
        "candidate_path": str(_module_file(quant_main, "quant_main")),
        "candidate_sha256": path_sha["candidate"],
        "sources": {
            name: {"path": str(_module_file(module, name)), "sha256": path_sha[name]}
            for name, module in (
                ("atom.models.qwen3", qwen3_module),
                ("atom.model_ops.layernorm", importlib_modules["atom.model_ops.layernorm"]),
                ("atom.model_ops.linear", importlib_modules["atom.model_ops.linear"]),
            )
        },
        "verified_source_pins": verified_pins,
        "startup_hooks": startup_hooks,
        "source_pin_manifest": str(
            Path(os.environ["M64_FUSION_SOURCE_PINS"]).resolve(strict=True)
        ),
        "cuda_initialized_before": cuda_flag,
        "cuda_initialized_after": cuda_flag,
        "installation_trigger": "verified inherited state from direct parent; no reinstall",
        "inherited_from_pid": previous["pid"],
        "quant_installed": bool(getattr(quant_main, "_INSTALLED", False)),
        "qwen3_hook_installed": qwen_hook_installed,
        "model_sensitive_rmsnorm": model_sensitive,
    }
    if fused_wrapper_receipt is not None:
        receipt["fused_wrapper"] = fused_wrapper_receipt
    receipt["receipt_path"] = str(
        Path(receipt_dir_value) / f"m64-fusion-startup-{os.getpid()}.json"
    )
    _write_receipt(Path(receipt_dir_value), receipt)
    setattr(sys, _BOOT_MARKER, receipt)
    return receipt
