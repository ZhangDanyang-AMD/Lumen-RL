"""Default-off: stop M-dependent Triton recompiles of two MXFP4 backward quantizers.

``_dual_layout_quant_mxfp4_kernel`` and ``_dequant_hadamard_quant_mxfp4_kernel``
take ``NUM_SCALE_COLS*`` / ``NUM_PACKED_COLS*`` / ``NUM_IN_SCALE_COLS`` as
``tl.constexpr``. Their values follow the token count M, which changes every
micro-batch, so each new M compiles a new kernel variant. The kernels read
those values only inside ``if SWIZZLE_SCALE`` / ``if SHUFFLE_*`` /
``if IN_SCALE_SWIZZLED`` branches; with the flag off the value is dead code,
so passing 0 there leaves every output byte unchanged and makes the variant
independent of M.

Enabled by ``RL2_JITFIX=1``. Writes one ``RL2_JITFIX`` line per process at exit.
"""

from __future__ import annotations

import atexit
import os
import sys

TARGET = "lumen.kernels.mxfp4"
RULES = {
    "_dual_layout_quant_mxfp4_kernel": (
        ("SWIZZLE_SCALE", ("NUM_SCALE_COLS_A", "NUM_SCALE_COLS_B")),
        ("SHUFFLE_B", ("NUM_PACKED_COLS_B",)),
    ),
    "_dequant_hadamard_quant_mxfp4_kernel": (
        ("SWIZZLE_SCALE", ("NUM_SCALE_COLS",)),
        ("SHUFFLE_DATA", ("NUM_PACKED_COLS",)),
        ("IN_SCALE_SWIZZLED", ("NUM_IN_SCALE_COLS",)),
    ),
}
_COUNTS = {name: {"launches": 0, "rewritten": 0, "kept": 0} for name in RULES}


class _KernelProxy:
    def __init__(self, kernel, name):
        self._kernel = kernel
        self._name = name

    def __getitem__(self, grid):
        launch = self._kernel[grid]
        rules = RULES[self._name]
        counts = _COUNTS[self._name]

        def run(*args, **kwargs):
            counts["launches"] += 1
            changed = False
            for flag, names in rules:
                if flag not in kwargs:
                    raise RuntimeError(f"RL2_JITFIX: {self._name} launched without {flag}=")
                if kwargs[flag]:
                    counts["kept"] += 1
                    continue
                for name in names:
                    if name in kwargs and kwargs[name] != 0:
                        kwargs[name] = 0
                        changed = True
            if changed:
                counts["rewritten"] += 1
                if counts["rewritten"] == 1:
                    print(f"RL2_JITFIX_FIRST_REWRITE pid={os.getpid()} kernel={self._name}",
                          file=sys.stderr, flush=True)
            return launch(*args, **kwargs)

        return run

    def __getattr__(self, name):
        return getattr(self._kernel, name)


def _patch(module) -> None:
    for name in RULES:
        kernel = getattr(module, name)
        if not isinstance(kernel, _KernelProxy):
            setattr(module, name, _KernelProxy(kernel, name))
    print(f"RL2_JITFIX_INSTALLED pid={os.getpid()} kernels={','.join(RULES)}", file=sys.stderr, flush=True)


def _report() -> None:
    if any(c["launches"] for c in _COUNTS.values()):
        print(f"RL2_JITFIX pid={os.getpid()} counts={_COUNTS}", file=sys.stderr, flush=True)


def install() -> None:
    from importlib.machinery import PathFinder

    atexit.register(_report)
    if TARGET in sys.modules:
        _patch(sys.modules[TARGET])
        return

    class _Finder:
        def find_spec(self, fullname, path=None, target=None):
            if fullname != TARGET:
                return None
            spec = PathFinder.find_spec(fullname, path)
            if spec is None or spec.loader is None:
                return spec
            loader = spec.loader

            class _Loader:
                def create_module(self, module_spec):
                    create = getattr(loader, "create_module", None)
                    return create(module_spec) if create is not None else None

                def exec_module(self, module):
                    loader.exec_module(module)
                    _patch(module)

                def __getattr__(self, name):
                    return getattr(loader, name)

            spec.loader = _Loader()
            return spec

    sys.meta_path.insert(0, _Finder())
