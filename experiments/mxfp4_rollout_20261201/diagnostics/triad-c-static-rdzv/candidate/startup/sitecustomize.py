"""Chain the existing RL sitecustomize with the optional native caller hook.

Place this directory before the existing RL compatibility directory on
PYTHONPATH and set LUMEN_ATOM_NATIVE_CALLER_BASE_SITECUSTOMIZE to its current
sitecustomize.py. That existing file continues to install every RL2 adapter.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


_BASE_ENV = "LUMEN_ATOM_NATIVE_CALLER_BASE_SITECUSTOMIZE"
_base_site = os.environ.get(_BASE_ENV)
if not _base_site:
    raise RuntimeError(f"{_BASE_ENV} must name the existing RL sitecustomize.py")
_base_path = Path(_base_site).resolve()
if not _base_path.is_file() or _base_path == Path(__file__).resolve():
    raise RuntimeError(f"invalid existing RL sitecustomize path: {_base_path}")

if os.environ.get("LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM") == "1":
    _package_root = str(Path(__file__).resolve().parent.parent)
    if _package_root not in sys.path:
        sys.path.insert(0, _package_root)
    from native_startup_adapter import install

    if not install():
        raise RuntimeError("native MXFP4 startup adapter did not install")

runpy.run_path(str(_base_path))

