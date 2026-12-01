"""Install the observer-off fixed-workload hook in each worker process."""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


_bench_root = Path(os.environ["NATIVE_MXFP4_FIXED_WORKLOAD_ROOT"]).resolve(strict=True)
_candidate_root = Path(os.environ["NATIVE_MXFP4_CALLER_ROOT"]).resolve(strict=True)
for _root in (str(_bench_root), str(_candidate_root)):
    if _root not in sys.path:
        sys.path.insert(0, _root)

# The frozen candidate startup chains the reviewed RL bootstrap in both arms.
# Its own model hook stays absent in A because the candidate opt-in is unset.
_candidate_site = _candidate_root / "startup" / "sitecustomize.py"
if not _candidate_site.is_file():
    raise RuntimeError(f"frozen caller startup hook is missing: {_candidate_site}")
runpy.run_path(str(_candidate_site.resolve()))

from benchmark_observer import install as _install_fixed_workload_observer

_install_fixed_workload_observer()
