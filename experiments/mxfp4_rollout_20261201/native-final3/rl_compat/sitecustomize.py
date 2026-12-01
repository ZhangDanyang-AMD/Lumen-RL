"""Default-off RL-harness adapters chained in front of Lumen-RL's rl_patch_boot.

Python imports only the first ``sitecustomize`` on ``sys.path``; this directory
is placed first on PYTHONPATH (which ATOM replicas inherit) and always chains
to the Lumen-RL bootstrap named by ``LUMEN_ATOM_RL_PATCH_BOOT_SITE``.

Switches (all default off, read in every interpreter):
  RL2_C2=1        forward-metadata cache (benchmark_fast_metadata.install)
  RL2_C3=1        C3 fast-key variant of the same cache (requires RL2_C2=1)
  RL2_ROPE=1      per-forward RoPE validation cache
  RL2_CUSEQLENS=1 cu_seqlens_k cache (native in alignment_main; env alias only)
  RL2_BF16_GLUON_PREDICATE=1  BF16 rollout only: restore AITER's removed
                  pa_decode_gluon_supports_arch from AITER's own CDNA/JIT
                  capability (same code as the precision-smoke BF16 arm).
  RL2_ACTOR_PROFILE_CALL=N    torch.profiler on the Nth actor update_policy call
  RL2_JITFIX=1    zero dead M-dependent constexprs of two MXFP4 backward
                  quantizers (no per-M Triton recompiles; outputs unchanged)
  RL2_FSDP_PREFETCH=N         explicit FSDP2 forward/backward prefetch depth
"""

from __future__ import annotations

import os
import runpy
import sys

_ON = ("1", "true", "yes", "on")


def _on(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in _ON


if _on("RL2_C3") and not _on("RL2_C2"):
    raise RuntimeError("RL2_C3 fast-key requires RL2_C2")
if _on("RL2_C2"):
    os.environ["LUMEN_ATOM_FORWARD_META_CACHE"] = "1"
if _on("RL2_C3"):
    os.environ["LUMEN_ATOM_FORWARD_META_FAST_KEY"] = "1"
if _on("RL2_ROPE"):
    os.environ["LUMEN_ATOM_ROPE_VALIDATION_CACHE"] = "1"
if _on("RL2_CUSEQLENS"):
    os.environ["LUMEN_ATOM_CUSEQLENS_CACHE"] = "1"

if _on("RL2_C2") or _on("RL2_ROPE"):
    from importlib.machinery import PathFinder

    _TARGET = "lumenrl.engine.inference.atom_patch.alignment_main"

    class _RL2AlignmentFinder:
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
                    installed = []
                    if _on("RL2_C2"):
                        if _on("RL2_C3"):
                            from benchmark_fast_metadata_c3 import install_fastkey as install_metadata

                            installed.append("c3_fastkey")
                        else:
                            from benchmark_fast_metadata import install as install_metadata

                            installed.append("c2")
                        install_metadata(module)
                    if _on("RL2_ROPE"):
                        from benchmark_rope_validation_cache import install as install_rope

                        install_rope(module)
                        installed.append("rope")
                    print(
                        f"RL2_SHIM_INSTALLED pid={os.getpid()} adapters={','.join(installed)}",
                        file=sys.stderr,
                        flush=True,
                    )

                def __getattr__(self, name):
                    return getattr(loader, name)

            spec.loader = _Loader()
            return spec

    if not any(isinstance(finder, _RL2AlignmentFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _RL2AlignmentFinder())

if _on("RL2_BF16_GLUON_PREDICATE"):
    if _on("LUMEN_ATOM_MXFP4_2D") or _on("LUMENRL_ATOM_OP_ALIGNMENT"):
        raise RuntimeError("RL2_BF16_GLUON_PREDICATE is only for the BF16/BF16 recipe")
    from importlib.machinery import PathFinder as _PathFinder

    _GLUON = "aiter.ops.triton.gluon.pa_decode_gluon"

    def _restore_predicate(module) -> None:
        existing = getattr(module, "pa_decode_gluon_supports_arch", None)
        if existing is None:

            def pa_decode_gluon_supports_arch() -> bool:
                return bool(
                    getattr(module, "GLUON_JIT_KERNEL_ENABLED", False)
                    and module.get_cdna_version() in (3, 4)
                )

            module.pa_decode_gluon_supports_arch = pa_decode_gluon_supports_arch
            print(f"RL2_BF16_GLUON_PREDICATE_INSTALLED pid={os.getpid()}", file=sys.stderr, flush=True)
        elif not callable(existing):
            raise RuntimeError("AITER pa_decode_gluon_supports_arch is not callable")

    class _RL2GluonFinder:
        def find_spec(self, fullname, path=None, target=None):
            if fullname != _GLUON:
                return None
            spec = _PathFinder.find_spec(fullname, path)
            if spec is None or spec.loader is None:
                return spec
            loader = spec.loader

            class _Loader:
                def create_module(self, module_spec):
                    create = getattr(loader, "create_module", None)
                    return create(module_spec) if create is not None else None

                def exec_module(self, module):
                    loader.exec_module(module)
                    _restore_predicate(module)

                def __getattr__(self, name):
                    return getattr(loader, name)

            spec.loader = _Loader()
            return spec

    if _GLUON in sys.modules:
        _restore_predicate(sys.modules[_GLUON])
    elif not any(isinstance(finder, _RL2GluonFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _RL2GluonFinder())

if os.environ.get("RL2_ACTOR_PROFILE_CALL"):
    from rl2_actor_profile import install as _install_actor_profile

    _install_actor_profile()

if _on("RL2_JITFIX"):
    from rl2_jitfix import install as _install_jitfix

    _install_jitfix()

if _on("RL2_GRAPH_RECEIPT"):
    from rl2_graph_receipt import install as _install_graph_receipt

    _install_graph_receipt()

if os.environ.get("RL2_FSDP_PREFETCH", "0") not in ("", "0"):
    from rl2_fsdp_prefetch import install as _install_fsdp_prefetch

    _install_fsdp_prefetch()

if _on("LUMEN_ATOM_NATIVE_MXFP4_GRAPH"):
    # Run in each fresh EngineCore/ModelRunner interpreter before ATOM imports
    # attention_mha, not just in the Ray server actor.
    from importlib.util import module_from_spec as _module_from_spec, spec_from_file_location as _spec_from_file_location
    from pathlib import Path as _Path

    _boot_site = os.environ.get("LUMEN_ATOM_RL_PATCH_BOOT_SITE")
    if not _boot_site:
        raise RuntimeError("native MXFP4 AITER compatibility needs the Lumen-RL boot path")
    _compat_path = _Path(_boot_site).resolve().parent.parent / "lumenrl/engine/inference/atom_patch/native_aiter_import_compat.py"
    _compat_spec = _spec_from_file_location("_rl2_native_aiter_import_compat", _compat_path)
    if _compat_spec is None or _compat_spec.loader is None:
        raise RuntimeError(f"cannot load native AITER adapter from {_compat_path}")
    _compat_module = _module_from_spec(_compat_spec)
    _compat_spec.loader.exec_module(_compat_module)
    if not _compat_module.install():
        raise RuntimeError("native MXFP4 AITER compatibility was not installed")
    print(f"NATIVE_MXFP4_AITER_IMPORT_COMPAT_INSTALLED pid={os.getpid()}", file=sys.stderr, flush=True)

_boot = os.environ.get("LUMEN_ATOM_RL_PATCH_BOOT_SITE")
if _boot:
    runpy.run_path(_boot)
