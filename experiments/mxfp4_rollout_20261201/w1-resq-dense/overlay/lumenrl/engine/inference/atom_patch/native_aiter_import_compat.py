"""AITER predicate compatibility matching the BF16 native attention arm.

Register an import hook without importing AITER at sitecustomize time. When
the pinned ATOM attention module first imports its Gluon wrapper, restore the
same CDNA/JIT capability predicate used by the BF16 native path before ATOM
binds the function. This does not force an attention backend or math path.
"""
from __future__ import annotations

import os
import sys
from importlib.machinery import PathFinder

_TARGET = "aiter.ops.triton.gluon.pa_decode_gluon"


def _on(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in {"1", "true", "yes", "on"}


def _restore(module) -> None:
    if not callable(getattr(module, "get_recommended_splits", None)):
        raise RuntimeError("unexpected AITER Gluon wrapper ABI")
    predicate = getattr(module, "pa_decode_gluon_supports_arch", None)
    if predicate is None:
        def pa_decode_gluon_supports_arch() -> bool:
            return bool(
                getattr(module, "GLUON_JIT_KERNEL_ENABLED", False)
                and module.get_cdna_version() in (3, 4)
            )

        module.pa_decode_gluon_supports_arch = pa_decode_gluon_supports_arch
    elif not callable(predicate):
        raise RuntimeError("invalid AITER Gluon architecture predicate")


def install() -> bool:
    if not _on("LUMEN_ATOM_NATIVE_MXFP4_GRAPH"):
        return False
    _alignment_effective = (
        os.environ.get("LUMENRL_ATOM_OP_ALIGNMENT", "0") == "1"
        and os.environ.get("LUMENRL_W1_LAST5", "0") != "1"
    )
    if _alignment_effective:
        raise RuntimeError("native MXFP4 graph route requires OP_ALIGNMENT=0")
    if os.environ.get("ATOM_FORCE_ATTN_TRITON", "0") != "0":
        raise RuntimeError("native MXFP4 graph route requires baseline attention selection")
    if _TARGET in sys.modules:
        _restore(sys.modules[_TARGET])
        return True

    class _Finder:
        _rl2_native_aiter_finder = True

        def find_spec(self, fullname, path=None, target=None):
            if fullname != _TARGET:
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
                    _restore(module)

                def __getattr__(self, name):
                    return getattr(loader, name)

            spec.loader = _Loader()
            return spec

    if not any(getattr(finder, "_rl2_native_aiter_finder", False) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
    return True
