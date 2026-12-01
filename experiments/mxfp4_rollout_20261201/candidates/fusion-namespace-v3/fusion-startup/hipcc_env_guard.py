"""Keep the M64 worker mode out of direct hipcc compiler subprocesses.

The model worker needs ``M64_FUSION_RUN_MODE`` for startup and import receipts.
AITER's lazy architecture probe calls ``hipcc`` with an inherited environment,
which would recursively execute this package's sitecustomize in the compiler
process. Strip only that variable for direct hipcc check_output calls; leave the
parent and every other child alone.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
from typing import Any


_INSTALLED = "_m64_hipcc_env_guard_original"


def _direct_hipcc(args: Any) -> bool:
    if isinstance(args, (list, tuple)):
        if not args:
            return False
        executable = args[0]
    else:
        executable = args
    try:
        return Path(os.fsdecode(os.fspath(executable))).name == "hipcc"
    except (TypeError, ValueError):
        return False


def install() -> bool:
    """Wrap ``check_output`` once, removing run mode only for direct hipcc."""
    if getattr(subprocess.check_output, _INSTALLED, None) is not None:
        return True

    original = subprocess.check_output

    def guarded_check_output(*args: Any, **kwargs: Any) -> Any:
        command = args[0] if args else kwargs.get("args")
        if _direct_hipcc(command):
            supplied_env = kwargs.get("env")
            inherited_env = os.environ if supplied_env is None else supplied_env
            if "M64_FUSION_RUN_MODE" in inherited_env:
                child_env = dict(inherited_env)
                child_env.pop("M64_FUSION_RUN_MODE", None)
                kwargs["env"] = child_env
        return original(*args, **kwargs)

    setattr(guarded_check_output, _INSTALLED, original)
    subprocess.check_output = guarded_check_output
    return True
