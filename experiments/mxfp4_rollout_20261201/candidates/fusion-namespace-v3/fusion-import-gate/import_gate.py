"""Fail-closed entrypoint check for M64 fusion startup receipts.

Call ``require_current_process()`` in both the precision-pair parent before
loading its driver and in every model-worker inventory before checkpoint/model
construction. A successful receipt proves import/hook setup, not GPU kernel
execution or numerical correctness.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any


_EXPECTED_SOURCE_SHA256 = {
    "atom.models.qwen3": "5aaba20b2b9dea9261de28bd03ff888fe37c93ecff35b95f6efa8e77d204e16c",
    "atom.model_ops.layernorm": "60aebc3caa83a6496260fe168f69f833ccd62c8d0d3b523c1ea1cd8f3a21a72c",
    "atom.model_ops.linear": "99d9c261494c29fb993243588bbd2704447e2d246dba9cedea66e2a4e653f468",
}
_EXPECTED_CANDIDATE_SHA256 = "81ac7e92ec19a7a37340a1852e1107ce86403687ea6143df92dfc7452bff4fb3"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_current_process(receipt_dir: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Require a successful, current-PID startup receipt and verify key pins."""
    marker = getattr(sys, "_lumen_m64_fusion_startup_receipt_v1", None)
    if isinstance(marker, dict) and marker.get("pid") != os.getpid():
        # Only the bootstrap's strict direct-parent/source/state audit can
        # convert inherited fork state into a child receipt.
        from fusion_startup_bootstrap import attest_inherited_process

        attest_inherited_process()
    directory_value = receipt_dir or os.environ.get("LUMEN_M64_FUSION_RECEIPT_DIR")
    if not directory_value or not str(directory_value).strip():
        raise RuntimeError("LUMEN_M64_FUSION_RECEIPT_DIR is required")
    directory = Path(directory_value)
    receipt_path = directory / f"m64-fusion-startup-{os.getpid()}.json"
    try:
        payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"current process lacks a valid M64 fusion startup receipt: {receipt_path}"
        ) from exc
    if payload.get("schema") != "lumen-m64-fusion-startup-v1":
        raise RuntimeError("unsupported M64 fusion startup receipt schema")
    if payload.get("mode") not in ("fusion", "baseline") or payload.get("run_mode") not in (
        "baseline",
        "fusion",
        "verify",
    ):
        raise RuntimeError("M64 fusion receipt has an unsupported startup mode")
    if not isinstance(payload.get("run_mode"), str) or not payload["run_mode"].strip():
        raise RuntimeError("M64 fusion receipt lacks the declared run mode")
    if payload.get("pid") != os.getpid() or payload.get("ok") is not True:
        raise RuntimeError("M64 fusion startup receipt is failed or belongs to another PID")
    marker = getattr(sys, "_lumen_m64_fusion_startup_receipt_v1", None)
    if not isinstance(marker, dict) or marker.get("pid") != os.getpid() or marker.get("ok") is not True:
        raise RuntimeError("M64 fusion startup was not attested in this interpreter")
    if payload.get("candidate_sha256") != _EXPECTED_CANDIDATE_SHA256:
        raise RuntimeError("M64 fusion startup receipt candidate pin mismatch")
    if os.environ.get("M64_FUSION_RUN_MODE") != payload.get("run_mode"):
        raise RuntimeError("M64 fusion run mode changed after startup attestation")
    mx_enabled = payload.get("quant_installed") is True
    if payload.get("mode") == "fusion" and (
        not mx_enabled or payload.get("qwen3_hook_installed") is not True
    ):
        raise RuntimeError("M64 fusion candidate/Qwen3 hooks were not recorded as installed")
    if payload.get("mode") == "baseline" and payload.get("qwen3_hook_installed") is not False:
        raise RuntimeError("baseline receipt incorrectly records fused Qwen3 hooks")
    if payload.get("model_sensitive_rmsnorm") != 1:
        raise RuntimeError("M64 fusion receipt does not attest the FINAL RMSNorm mode")
    pins = payload.get("verified_source_pins")
    if not isinstance(pins, dict) or not pins:
        raise RuntimeError("M64 fusion receipt has no verified pre-import source pins")
    for path_text, expected in pins.items():
        path = Path(path_text)
        if not path.is_absolute() or not path.is_file():
            raise RuntimeError(f"pinned source disappeared after startup: {path_text}")
        if _sha256(path) != expected:
            raise RuntimeError(f"pinned source changed after startup: {path_text}")
    startup_hooks = payload.get("startup_hooks")
    if not isinstance(startup_hooks, dict) or set(startup_hooks) != {
        "precision_pair_base_sitecustomize",
        "lumen_rl_sitecustomize",
    }:
        raise RuntimeError("M64 fusion receipt lacks both approved startup hook pins")
    for entry in startup_hooks.values():
        if not isinstance(entry, dict) or pins.get(entry.get("path")) != entry.get("sha256"):
            raise RuntimeError("M64 fusion startup hook receipt is not source-pinned")
    sources = payload.get("sources")
    if not isinstance(sources, dict):
        raise RuntimeError("M64 fusion receipt has no pinned ATOM source inventory")
    for module_name, expected in _EXPECTED_SOURCE_SHA256.items():
        if not isinstance(sources.get(module_name), dict) or sources[module_name].get("sha256") != expected:
            raise RuntimeError(f"M64 fusion receipt source pin mismatch: {module_name}")
    quant_main = sys.modules.get("lumenrl.engine.inference.atom_patch.quant_main")
    qwen3 = sys.modules.get("atom.models.qwen3")
    layernorm = sys.modules.get("atom.model_ops.layernorm")
    linear = sys.modules.get("atom.model_ops.linear")
    if any(module is None for module in (quant_main, qwen3, layernorm, linear)):
        raise RuntimeError("M64 fusion candidate or ATOM modules are not loaded in this process")
    if bool(getattr(quant_main, "_INSTALLED", False)) != (payload.get("quant_installed") is True):
        raise RuntimeError("M64 fusion in-memory candidate state differs from its receipt")
    qwen_hook = bool(
        getattr(qwen3.Qwen3DecoderLayer, "_lumen_m64_fused_installed", False)
    )
    if qwen_hook != (payload.get("qwen3_hook_installed") is True):
        raise RuntimeError("M64 fusion in-memory Qwen3 hook state differs from receipt")
    try:
        model_sensitive = int(layernorm.envs.ATOM_USE_MODEL_SENSITIVE_RMSNORM)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError("effective model-sensitive RMSNorm mode is unavailable") from exc
    if model_sensitive != 1:
        raise RuntimeError("effective RMSNorm mode is not model-sensitive")
    if not any(type(finder).__name__ == "_AtomPatchFinder" for finder in sys.meta_path):
        raise RuntimeError("approved Lumen-RL ATOM import finder is no longer installed")
    if payload.get("mode") == "fusion":
        wrapper = payload.get("fused_wrapper")
        parameters = wrapper.get("signature_parameters") if isinstance(wrapper, dict) else None
        if not isinstance(parameters, list) or not {
            "model_sensitive_rmsnorm",
            "transpose_scale",
        }.issubset(parameters):
            raise RuntimeError("M64 fusion receipt lacks the public fused-op signature contract")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt-dir", default=None)
    parser.add_argument(
        "--require-no-gpu",
        action="store_true",
        help="bootstrap and require that startup imports did not initialize CUDA",
    )
    args = parser.parse_args()
    receipt = require_current_process(args.receipt_dir)
    if args.require_no_gpu and receipt.get("cuda_initialized_after") is not False:
        raise RuntimeError("--require-no-gpu requires a confirmed cuda_initialized_after=false receipt")
    print(
        "M64_FUSION_IMPORT_GATE_OK "
        f"pid={os.getpid()} mode={receipt['mode']} candidate_sha256={receipt['candidate_sha256']} "
        f"receipt={receipt['receipt_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
