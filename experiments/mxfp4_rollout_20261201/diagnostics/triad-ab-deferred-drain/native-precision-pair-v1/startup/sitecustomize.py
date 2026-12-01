"""Chain the pinned RL bootstrap, then install the precision-pair observer.

This hook deliberately never imports the legacy model-gate startup or the
candidate startup.  It runs the approved base compatibility hook first so the
Lumen-RL ``_AtomPatchFinder`` is installed before the observer wraps imports.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


_ROOT_ENV = "NATIVE_PRECISION_PAIR_ROOT"
_BASE_ENV = "LUMEN_ATOM_NATIVE_CALLER_BASE_SITECUSTOMIZE"
_BASE_MARKER = "_native_precision_pair_base_sitecustomize_chained"


def _install() -> None:
    root_value = os.environ.get(_ROOT_ENV)
    if not root_value:
        return

    root = Path(root_value).resolve(strict=True)
    if not (root / "precision_pair_observer.py").is_file():
        raise RuntimeError(f"precision-pair observer is missing from {root}")
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)

    base_value = os.environ.get(_BASE_ENV)
    if not base_value:
        raise RuntimeError(f"{_BASE_ENV} is required for precision-pair startup")
    base = Path(base_value).resolve(strict=True)
    if not base.is_file():
        raise RuntimeError(f"pinned RL compatibility hook is not a file: {base}")

    # The base hook chains to Lumen-RL's rl_patch_boot and installs its
    # _AtomPatchFinder.  Run it before adding the observer's import wrapper.
    if not getattr(sys, _BASE_MARKER, False):
        runpy.run_path(str(base))
        setattr(sys, _BASE_MARKER, True)

    from precision_pair_observer import install

    install()


_install()
