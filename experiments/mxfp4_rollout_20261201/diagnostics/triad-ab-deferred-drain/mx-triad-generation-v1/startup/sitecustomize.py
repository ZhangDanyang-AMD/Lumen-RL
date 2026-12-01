"""Guarded process bootstrap for the A/B MX log-probability triad.

The parent starts this hook before the driver has selected a prompt and built
the private schedule. It installs the precision-pair observer immediately so
the driver's early parent-install check passes. The B adapter is attached to
ModelRunner imports only in teacher-forced mode; its schedule environment is
set later by generation_driver._setup_runtime_environment.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import runpy
import sys


_MARKER = "_mx_logprob_triad_startup_dispatcher_v1"
_ACTIVATE = "_mx_logprob_triad_startup_dispatcher_activate_v1"
_BOOTSTRAP_MARKER = "_mx_logprob_triad_bootstrap_initialized_v1"


def _required_path(env_name: str) -> Path:
    value = os.environ.get(env_name)
    if not value:
        raise RuntimeError(f"{env_name} is required by the triad startup dispatcher")
    path = Path(value).resolve(strict=True)
    if not path.is_dir():
        raise RuntimeError(f"{env_name} must name a directory: {path}")
    return path


def _b_adapter_root() -> Path:
    generation_root = Path(__file__).resolve().parent.parent
    adapter_root = generation_root.parent / "mx-triad-atom-v1"
    adapter_root = adapter_root.resolve(strict=True)
    if not (adapter_root / "atom_teacher_forced_b1.py").is_file():
        raise RuntimeError("the pinned ATOM B adapter is missing")
    return adapter_root


def activate_after_driver_setup() -> str:
    """Refresh the observer after schedule setup if ModelRunner was preloaded."""
    if os.environ.get("TRIAD_MODE") != "teacher-forced":
        return "generation-mode"
    if not os.environ.get("LUMEN_MX_LOGPROB_TRIAD_B_CONFIG"):
        raise RuntimeError("B dispatcher activation preceded private schedule setup")
    observer = importlib.import_module("precision_pair_observer")
    expected_root = Path(os.environ["NATIVE_PRECISION_PAIR_ROOT"]).resolve(strict=True)
    if Path(observer.__file__).resolve().parent != expected_root:
        raise RuntimeError("precision-pair observer import escaped its verified package root")
    # install() re-wraps an already imported ModelRunner, and its wrapped loader
    # handles the normal case where Ray/vLLM imports ModelRunner afterward.
    observer.install()
    return "precision-observer-refreshed"


def initialize() -> None:
    if getattr(sys, _BOOTSTRAP_MARKER, False):
        setattr(sys, _MARKER, True)
        setattr(sys, _ACTIVATE, activate_after_driver_setup)
        return
    mode = os.environ.get("TRIAD_MODE")
    if mode not in {"generation", "teacher-forced"}:
        raise RuntimeError("TRIAD_MODE must be generation or teacher-forced before Python startup")

    generation_root = Path(__file__).resolve().parent.parent
    expected_roots = {
        "NATIVE_MXFP4_MODEL_GATE_ROOT": Path(os.environ.get("NATIVE_MXFP4_MODEL_GATE_ROOT", "")),
        "NATIVE_MXFP4_CALLER_ROOT": Path(os.environ.get("NATIVE_MXFP4_CALLER_ROOT", "")),
        "NATIVE_PRECISION_PAIR_ROOT": Path(os.environ.get("NATIVE_PRECISION_PAIR_ROOT", "")),
    }
    if not (generation_root / "generation_driver.py").is_file():
        raise RuntimeError("triad startup directory does not resolve to the pinned generation package")
    for env_name, raw in expected_roots.items():
        root = _required_path(env_name)
        if raw.resolve(strict=True) != root:
            raise RuntimeError(f"{env_name} path normalization changed unexpectedly")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

    atom_root = _b_adapter_root()
    if str(atom_root) not in sys.path:
        sys.path.insert(0, str(atom_root))
    os.environ["TRIAD_ATOM_ADAPTER_ROOT"] = str(atom_root)

    precision_root = Path(os.environ["NATIVE_PRECISION_PAIR_ROOT"]).resolve(strict=True)
    precision_site = precision_root / "startup" / "sitecustomize.py"
    if not precision_site.is_file():
        raise RuntimeError("verified precision-pair sitecustomize is absent from the package")
    if not getattr(sys, "_native_precision_pair_sitecustomize_chained", False):
        runpy.run_path(str(precision_site))
        setattr(sys, "_native_precision_pair_sitecustomize_chained", True)

    # The base startup above must record this process before the driver checks
    # its parent-install receipt. It also preserves Lumen-RL's _AtomPatchFinder.
    events_path = os.environ.get("NATIVE_MXFP4_MODEL_GATE_EVENTS")
    if not events_path:
        raise RuntimeError("NATIVE_MXFP4_MODEL_GATE_EVENTS is required for triad observer evidence")
    setattr(sys, _BOOTSTRAP_MARKER, True)
    setattr(sys, _MARKER, True)
    setattr(sys, _ACTIVATE, activate_after_driver_setup)


if os.environ.get("TRIAD_MODE"):
    initialize()
