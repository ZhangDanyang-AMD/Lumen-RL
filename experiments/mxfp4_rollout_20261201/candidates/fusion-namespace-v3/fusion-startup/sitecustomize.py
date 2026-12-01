"""Chain the approved observer, then install and attest the M64 import route."""
from __future__ import annotations

import functools
import os
from pathlib import Path
import runpy
import sys


def _install():
    if not os.environ.get("M64_FUSION_RUN_MODE"):
        return
    from hipcc_env_guard import install as install_hipcc_env_guard
    if install_hipcc_env_guard() is not True:
        raise RuntimeError("M64 hipcc child environment guard failed to install")
    package = Path(__file__).resolve().parent.parent
    gate_root = package / "fusion-import-gate"
    sys.path.insert(0, str(gate_root))
    runpy.run_path(str(package / "native-precision-pair-v1/startup/sitecustomize.py"))
    import precision_pair_observer as pair
    from import_gate import require_current_process

    original_wrap = pair._wrap_model_runner

    def guarded_wrap(module):
        original_wrap(module)
        cls = module.ModelRunner
        original_build = cls._build_and_load_model
        if getattr(original_build, "_m64_prebuild_gate", False):
            return

        @functools.wraps(original_build)
        def build(self, *args, **kwargs):
            require_current_process()
            return original_build(self, *args, **kwargs)

        build._m64_prebuild_gate = True
        cls._build_and_load_model = build

    pair._wrap_model_runner = guarded_wrap
    if "atom.model_engine.model_runner" in sys.modules:
        guarded_wrap(sys.modules["atom.model_engine.model_runner"])

    from fusion_startup_bootstrap import install_after_precision_pair_startup
    install_after_precision_pair_startup()
    require_current_process()
    if os.environ.get("M64_FUSION_OBSERVER") == "1":
        observer_root = Path(os.environ["M64_FUSION_OBSERVER_ROOT"]).resolve(strict=True)
        sys.path.insert(0, str(observer_root))
        from fusion_model_observer import install
        if install() is not True:
            raise RuntimeError("explicit M64 correctness observer failed to install")


_install()
