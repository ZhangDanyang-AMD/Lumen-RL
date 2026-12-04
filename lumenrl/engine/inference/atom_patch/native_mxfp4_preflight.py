"""Fail-closed preflight for the isolated native-graph MXFP4 FINAL arm.

This route deliberately does not call or change ``require_clean_atom_main``:
it requires OP_ALIGNMENT and aligned-graph flags off, then checks the same
pinned ATOM source identity, selected MXFP4-2D parser/GEMM hooks, lifecycle
adapter, and worker refit receipt API independently.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

_CONFIG_SHA256 = "aabbafb2e19f707a761eec3a1944aae9e936254d042f20db1820da84f035276b"
_SOURCES = {
    "atom/model_ops/linear.py": "99d9c261494c29fb993243588bbd2704447e2d246dba9cedea66e2a4e653f468",
    "atom/model_ops/attention_mha.py": "cafa342a29c060a94610b42b4fb87112ea26812b7c1dc019784f0b3088c35358",
    "atom/rollout/weight_updater.py": "b599eabcb1d21befec0b087dbc99cbced966b0d613da027757cb3322a019832c",
    "atom/rollout/model_runner_ext.py": "a98580781d1dd0b079e53a5205c0e01d2d546fcea54aec7d9f4defff4f38e280",
    "atom/model_engine/engine_utility.py": "afbf5f7a6b7bd7af3e061f7ca6733907981c5d09092bfb578fa9d4bb425fac94",
}
_TRUE = frozenset(("1", "true", "yes", "on"))


def _on(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in _TRUE


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError("native MXFP4 preflight: " + message)


def validate_native_environment() -> None:
    _require(_on("LUMEN_ATOM_NATIVE_MXFP4_GRAPH"), "native route opt-in is missing")
    _require(_on("LUMEN_ATOM_RL_PATCH"), "Lumen-RL patch hook is disabled")
    _require(_on("LUMEN_ATOM_MXFP4_2D"), "MXFP4-2D is disabled")
    _require(_on("LUMEN_ATOM_MAIN_LIFECYCLE"), "main lifecycle adapter is disabled")
    _require(not _on("LUMEN_ATOM_CLEAN_MAIN_RECIPE"), "aligned clean-main recipe must stay off")
    _require(not _on("LUMENRL_ATOM_OP_ALIGNMENT"), "operator alignment must stay off")
    _require(not _on("LUMEN_ATOM_MAIN_AITER_COMPAT"), "aligned AITER adapter must stay off")
    _require(not _on("LUMEN_ATOM_ALIGNED_GRAPH"), "aligned graph must stay off")
    _require(not _on("LUMEN_ATOM_ALIGNED_GRAPH_PAGED"), "aligned paged graph must stay off")
    _require(not _on("ATOM_ALIGNED_KV_PACK"), "aligned KV pack must stay off")
    _require(not _on("ATOM_FORCE_ATTN_TRITON"), "baseline attention selection must stay active")
    _require(not os.environ.get("LUMENRL_ATOM_ATTENTION_CONFIG"),
             "aligned attention policy must not be mounted")
    _require(_on("ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM"), "public non-shuffle GEMM is disabled")


def require_native_mxfp4_main(*, atom_root: str) -> dict[str, object]:
    validate_native_environment()

    import atom.model_ops.attention_mha as mha
    import atom.model_ops.embed_head as embed
    from atom import config
    from atom.model_ops import linear
    from atom.quant_spec import QuarkOnlineParser

    root = Path(atom_root).resolve()
    config_path = Path(config.__file__).resolve()
    _require(config_path == root / "atom" / "config.py", f"wrong ATOM config path {config_path}")
    config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    _require(config_sha == _CONFIG_SHA256, "ATOM config is not pinned clean main 456ba2a")
    for module, relative in ((mha, "atom/model_ops/attention_mha.py"),
                             (linear, "atom/model_ops/linear.py")):
        _require(Path(module.__file__).resolve() == root / relative, f"wrong imported ATOM {relative}")
    for relative, expected in _SOURCES.items():
        path = (root / relative).resolve()
        _require(path.is_relative_to(root) and path.is_file(), f"missing/relocated source {relative}")
        _require(hashlib.sha256(path.read_bytes()).hexdigest() == expected,
                 f"pinned source hash mismatch: {relative}")

    _require(not getattr(linear.LinearBase, "_lumen_alignment_main_installed", False),
             "aligned linear hook unexpectedly installed")
    _require(not getattr(mha.PagedAttentionImpl, "_lumen_alignment_main_installed", False),
             "aligned attention hook unexpectedly installed")
    _require(not getattr(embed, "_lumen_alignment_main_installed", False),
             "aligned head hook unexpectedly installed")

    from lumenrl.engine.inference.atom_patch import lifecycle_main, quant_main
    _require(quant_main.install(), "MXFP4-2D quant hook was not installed")
    spec = QuarkOnlineParser().parse(
        {"global_quant_config": "mxfp4_2d", "exclude_layer": ["lm_head"]}
    ).global_spec
    _require(getattr(spec, "weight_block_2d", False) is True, "MXFP4-2D parser hook missing")
    _require(linear.use_fp4_non_shuffle_triton_gemm(), "non-shuffle GEMM dispatch is not selected")
    _require(callable(getattr(linear, "gemm_afp4wfp4", None)), "public AITER MXFP4 GEMM is unavailable")
    from aiter.ops.triton.gemm_afp4wfp4 import gemm_afp4wfp4
    binding = linear.gemm_afp4wfp4
    _require((binding.__module__, binding.__qualname__, binding.__code__.co_filename)
             == (gemm_afp4wfp4.__module__, gemm_afp4wfp4.__qualname__, gemm_afp4wfp4.__code__.co_filename),
             "MXFP4 GEMM binding differs from the public AITER API")
    _require(lifecycle_main.install_lifecycle_main(), "main lifecycle adapter was not installed")

    from atom.model_engine.engine_utility import EngineUtilityHandler
    from atom.rollout.weight_updater import WeightUpdaterMixin
    _require(EngineUtilityHandler._UTILITY_HANDLERS.get("get_lumen_refit_receipts")
             == "_handle_get_lumen_refit_receipts", "ModelRunner receipt RPC missing")
    _require(getattr(WeightUpdaterMixin, "_lumen_mxfp4_2d_refit_installed", False) is True,
             "MXFP4-2D refit hook missing in the actor process")
    _require(os.environ.get("LUMEN_A8W4") == "1", "A8W4 compute opt-in missing")
    from aiter.ops.triton.gemm.basic.gemm_afp8wfp4 import gemm_afp8wfp4
    from lumen.ops.quantize.a8w4 import _probe_a8w4
    mode = os.environ.get("LUMEN_A8W4_MATH_BACKEND")
    _require(mode == "native_mxfp8_mxfp4", "Native A8W4 backend required")
    expected = gemm_afp8wfp4
    _require(_probe_a8w4()[0] is expected, "A8W4 math backend binding differs")
    return {"route": "native_mxfp4_graph", "compute": "A8W4",
            "math_backend": mode, "gemm_compute_dtype": "MXFP8xMXFP4", "accumulator_dtype": "fp32",
            "backward": "native_A8W4_dgrad_A8W8_wgrad",
            "activation": "MXFP8_1x32", "weight": "MXFP4_Even32x32",
            "atom_config_path": str(config_path),
            "atom_config_sha256": config_sha, "op_alignment": False,
            "aligned_graph": False,
            "gemm": expected.__module__ + "." + expected.__qualname__}
