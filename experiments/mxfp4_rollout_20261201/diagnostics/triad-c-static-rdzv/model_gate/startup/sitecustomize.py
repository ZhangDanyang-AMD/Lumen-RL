"""Chain the frozen caller hook, existing RL bootstrap, and gate observers."""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


if os.environ.get("NATIVE_MXFP4_MODEL_GATE_ROOT"):
    _gate_root = Path(os.environ["NATIVE_MXFP4_MODEL_GATE_ROOT"]).resolve(strict=True)
    _candidate_root = Path(os.environ["NATIVE_MXFP4_CALLER_ROOT"]).resolve(strict=True)
    _manifest = (_gate_root / "gate_manifest.json").resolve(strict=True)
    if not _manifest.is_relative_to(_gate_root):
        raise RuntimeError("model-gate manifest escaped its read-only package root")
    for _root in (str(_gate_root), str(_candidate_root)):
        if _root not in sys.path:
            sys.path.insert(0, _root)

    from gate_contract import verify_candidate_manifest

    _pins = __import__("json").loads(_manifest.read_text(encoding="utf-8"))
    verify_candidate_manifest(
        _candidate_root, _pins["candidate_manifest_sha256"]
    )
    if os.environ.get("LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM") != "1":
        raise RuntimeError("model-gate startup requires the explicit caller opt-in")

    _candidate_site = _candidate_root / "startup" / "sitecustomize.py"
    if not _candidate_site.is_file():
        raise RuntimeError(f"frozen caller startup hook is missing: {_candidate_site}")
    # The frozen hook installs native_startup_adapter before chaining the
    # already-approved RL compatibility bootstrap. It is executed by path so
    # this package stays first on PYTHONPATH in every EngineCore worker.
    runpy.run_path(str(_candidate_site.resolve()))

    from model_gate_observer import install as _install_model_gate_observer

    _install_model_gate_observer()
