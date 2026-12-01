"""Runtime-only paired-path observer for the real Qwen3 M64 fusion edge.

The observer installs only for the verify arm. It captures GPU tensor owners
while ATOM records its real ReqGraph B64 graph, then synchronizes and compares
the graph-owned outputs after the first timed B64 replay in each frozen
context. It never copies tensor contents to the host or writes tensor payloads.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import json
import os
import re
import sys
import threading
import types
from pathlib import Path
from typing import Any

from m64_fusion_contract import SCHEMA


ENABLE_ENV = "M64_FUSION_OBSERVER"
MODE_ENV = "M64_FUSION_RUN_MODE"
ROOT_ENV = "M64_FUSION_OBSERVER_ROOT"
EVENT_DIR_ENV = "M64_FUSION_EVENT_DIR"
RESULT_ENV = "M64_FUSION_RESULT"
PHASE_ENV = "NATIVE_MXFP4_MODEL_GATE_PHASE_FILE"
MODEL_GATE_ROOT_ENV = "NATIVE_MXFP4_MODEL_GATE_ROOT"
PRECISION_ENV = "NATIVE_PRECISION_PAIR_PRECISION"
ARM_ENV = "NATIVE_MXFP4_FIXED_WORKLOAD_ARM"
FUSED_ENV = "LUMEN_ATOM_MXFP4_2D_FUSED_RMS_M64"
PREQUANT_ENV = "LUMEN_ATOM_MXFP4_2D_PREQUANTIZED"
MODEL_SENSITIVE_ENV = "ATOM_USE_MODEL_SENSITIVE_RMSNORM"
NONSHUFFLE_ENV = "ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM"

EXPECTED_QUANT_MAIN_SHA256 = "81ac7e92ec19a7a37340a1852e1107ce86403687ea6143df92dfc7452bff4fb3"
EXPECTED_FUSED_WRAPPER_SHA256 = "40c771d7119dda9cea76e6d78137f6f0ed2d16eec33edfb2bf0f41c4905c1b4a"
EXPECTED_MODEL_CONFIG_SHA256 = "3bd01d7ad7a2e203ecbbe84e24087a51c6d2a108ee4bcc42d0016bf49564983a"
TARGET_LAYER_COUNT = 36
TARGET_M = 64
TARGET_K = 4096
TARGET_N = 24576
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.post_attention_layernorm$")
_GATEUP_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.gate_up_proj$")
_TIMED_PHASE_RE = re.compile(r"^context2048_timed_1$")
_OBSERVED_MARKER = "_m64_fusion_model_observer_v1"
_REGION_MODULE_MARKER = "_m64_fusion_region_graph_hooked_v1"
_RUNNER_MODULE_MARKER = "_m64_fusion_model_runner_hooked_v1"

_LOCK = threading.RLock()
_EVENT_LOCK = threading.Lock()
_INSTALL_PIDS: set[int] = set()
_STATE: dict[str, Any] = {
    "pid": None,
    "quant_main": None,
    "linear_module": None,
    "torch": None,
    "public_fused_api": None,
    "inventory": None,
    "worker_id": None,
    "quant_main_sha256": None,
    "norm_by_layer": {},
    "gateup_by_layer": {},
    "layer_index_by_norm_id": {},
    "split_norm_forward": None,
    "original_fused": None,
    "original_gemm": None,
    "capture_contexts": {},
    "seen_phases": set(),
    "observations": [],
    "producer_calls_by_phase": {},
    "consumer_calls_by_phase": {},
}
_TLS = threading.local()


def _sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _append_event(event: dict[str, Any]) -> None:
    event_dir = Path(os.environ[EVENT_DIR_ENV])
    event_dir.mkdir(parents=True, exist_ok=True)
    path = event_dir / f"fusion-observer-{os.getpid()}.jsonl"
    line = (json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    with _EVENT_LOCK:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            if os.write(fd, line) != len(line):
                raise RuntimeError("short append while writing M64 observer event")
        finally:
            os.close(fd)


def _atomic_result(payload: dict[str, Any]) -> None:
    path = Path(os.environ[RESULT_ENV])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    data = (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode("utf-8")
    with open(temporary, "wb") as target:
        target.write(data)
        target.flush()
        os.fsync(target.fileno())
    os.replace(temporary, path)


def _phase() -> str:
    marker = os.environ.get(PHASE_ENV)
    if not marker:
        return "unmarked"
    try:
        return Path(marker).read_text(encoding="utf-8").strip() or "unmarked"
    except OSError:
        return "unmarked"


def _stable(value: Any) -> str:
    def safe(obj: Any):
        if isinstance(obj, tuple):
            return [safe(item) for item in obj]
        if isinstance(obj, list):
            return [safe(item) for item in obj]
        if isinstance(obj, dict):
            return {str(key): safe(item) for key, item in obj.items()}
        if isinstance(obj, (str, int, float, bool)) or obj is None:
            return obj
        return f"<{type(obj).__module__}.{type(obj).__qualname__}>"

    return json.dumps(safe(value), separators=(",", ":"), sort_keys=True)


def _read_source_pin(name: str) -> str:
    gate_root = Path(os.environ[MODEL_GATE_ROOT_ENV]).resolve(strict=True)
    manifest_path = (gate_root / "gate_manifest.json").resolve(strict=True)
    if not manifest_path.is_relative_to(gate_root):
        raise RuntimeError("model-gate manifest escapes the pinned observer root")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "native-mxfp4-real-model-gate-v2":
        raise RuntimeError("unsupported model-gate source manifest")
    digest = manifest.get("source_sha256", {}).get(name)
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise RuntimeError(f"model-gate manifest lacks the {name} source pin")
    return digest


def _verify_module_source(module: Any, name: str) -> str:
    source = getattr(module, "__file__", None)
    if not source:
        raise RuntimeError(f"imported {name} module has no source path")
    actual = _sha256(Path(source).resolve(strict=True))
    expected = _read_source_pin(name)
    if actual != expected:
        raise RuntimeError(f"{name} source drift: {actual} != {expected}")
    return actual


def _module_prefix(module_name: str, module: Any) -> str:
    prefix = getattr(module, "prefix", None)
    return prefix if isinstance(prefix, str) and prefix else module_name


def _validate_config(worker: Any) -> None:
    config = getattr(worker, "config", None)
    hf_config = getattr(config, "hf_config", None)
    layers = getattr(hf_config, "num_hidden_layers", None)
    hidden = getattr(hf_config, "hidden_size", None)
    intermediate = getattr(hf_config, "intermediate_size", None)
    if (layers, hidden, intermediate) != (36, TARGET_K, 12288):
        raise RuntimeError(
            "M64 fusion observer requires the pinned Qwen3-8B model config "
            f"(layers,hidden,intermediate)=(36,4096,12288), got {(layers, hidden, intermediate)}"
        )
    model_path = Path(str(getattr(config, "model", ""))).resolve(strict=True)
    model_config = (model_path / "config.json").resolve(strict=True)
    if not model_config.is_relative_to(model_path):
        raise RuntimeError("real model config escaped the mounted model root")
    config_hash = _sha256(model_config)
    if config_hash != EXPECTED_MODEL_CONFIG_SHA256:
        raise RuntimeError(f"Qwen3 Base model config source drift: {config_hash}")
    _STATE["model_config_sha256"] = config_hash


def _validate_inventory(worker: Any) -> dict[str, Any]:
    _validate_config(worker)
    rank = int(getattr(worker, "rank", -1))
    world = int(getattr(worker, "world_size", -1))
    if (rank, world) != (0, 1):
        raise RuntimeError(f"M64 model observer requires TP1 rank0; got rank/world={rank}/{world}")
    model = getattr(worker, "model", None)
    named_modules = getattr(model, "named_modules", None)
    if not callable(named_modules):
        raise RuntimeError("ModelRunner did not expose the loaded model module tree")
    norms: dict[int, Any] = {}
    consumers: dict[int, Any] = {}
    names: dict[int, dict[str, str]] = {}
    for raw_name, module in named_modules():
        prefix = _module_prefix(str(raw_name), module)
        norm_match = _LAYER_RE.search(prefix)
        gate_match = _GATEUP_RE.search(prefix)
        if norm_match:
            index = int(norm_match.group(1))
            if index in norms:
                raise RuntimeError(f"duplicate post_attention_layernorm for layer {index}")
            norms[index] = module
            names.setdefault(index, {})["norm"] = prefix
        if gate_match:
            index = int(gate_match.group(1))
            if index in consumers:
                raise RuntimeError(f"duplicate gate_up_proj for layer {index}")
            consumers[index] = module
            names.setdefault(index, {})["gateup"] = prefix

    expected = set(range(TARGET_LAYER_COUNT))
    if set(norms) != expected or set(consumers) != expected:
        raise RuntimeError(
            "loaded Qwen3 model is missing or has extra target layers: "
            f"norms={sorted(norms)}, gate_up={sorted(consumers)}"
        )

    for index in range(TARGET_LAYER_COUNT):
        norm = norms[index]
        layer = consumers[index]
        relation = getattr(norm, "_lumen_mxfp4_2d_gate_up_ref", None)
        if not callable(relation) or relation() is not layer:
            raise RuntimeError(f"layer {index} norm weakref does not own its live gate_up_proj")
        if not getattr(layer, "_lumen_m64_gateup_consumer", False):
            raise RuntimeError(f"layer {index} gate_up_proj lacks the candidate consumer marker")
        if not getattr(layer, "mxfp4_2d", False) or getattr(layer, "_mxfp4_2d_shape", None) != (TARGET_N, TARGET_K):
            raise RuntimeError(f"layer {index} gate_up_proj is not the selected MXFP4 [24576,4096] target")
        weight = getattr(norm, "weight", None)
        if tuple(getattr(weight, "shape", ())) != (TARGET_K,) or str(getattr(weight, "dtype", "")) != "torch.bfloat16":
            raise RuntimeError(f"layer {index} post_attention_layernorm weight is not BF16 [4096]")

    _STATE["norm_by_layer"] = norms
    _STATE["gateup_by_layer"] = consumers
    _STATE["layer_index_by_norm_id"] = {id(module): index for index, module in norms.items()}
    return {
        "model_config_sha256": _STATE["model_config_sha256"],
        "layer_indices": list(range(TARGET_LAYER_COUNT)),
        "paired_norm_count": len(norms),
        "mxfp4_gateup_count": len(consumers),
        "ownership_verified": True,
        "layers": [
            {"layer_index": index, "norm_prefix": names[index]["norm"], "gateup_prefix": names[index]["gateup"]}
            for index in range(TARGET_LAYER_COUNT)
        ],
    }


def _byte_equal(left: Any, right: Any, torch: Any) -> bool:
    if left is None or right is None:
        return left is right
    if tuple(left.shape) != tuple(right.shape) or left.dtype != right.dtype or left.device != right.device:
        return False
    left_bytes = left.contiguous().view(torch.uint8)
    right_bytes = right.contiguous().view(torch.uint8)
    return bool(torch.equal(left_bytes, right_bytes))


def _both_finite(left: Any, right: Any, torch: Any) -> bool:
    """Check replayed BF16 outputs after an explicit synchronization."""
    if left is None or right is None:
        return left is right
    left_finite = torch.isfinite(left).all().item()
    right_finite = torch.isfinite(right).all().item()
    return bool(left_finite and right_finite)


def _is_diagnostic_phase(value: str) -> bool:
    return _TIMED_PHASE_RE.fullmatch(value) is not None


def _consumer_pair_key(payload: Any, scales: Any) -> tuple[int, int]:
    return int(payload.data_ptr()), int(scales.data_ptr())


def _bind_captured_consumer_pair(context: dict[str, Any], payload: Any, scales: Any, result: Any) -> bool:
    """Bind the actual gate-up forward result to its producer pair by storage identity."""
    pair_key = _consumer_pair_key(payload, scales)
    for captured in context["layers"].values():
        owner = captured["captured"]
        if (owner["payload_ptr"], owner["scale_ptr"]) == pair_key:
            if owner["consumer_seen"]:
                raise RuntimeError("the same captured MXFP4 pair reached its consumer more than once")
            owner["fused_gateup_gemm_bf16"] = result
            owner["consumer_seen"] = True
            context["consumer_dispatch_count"] += 1
            return True
    return False


def _route_receipt() -> dict[str, Any]:
    return {
        "m64_fused_enabled": os.environ.get(FUSED_ENV),
        "prequantized_enabled": os.environ.get(PREQUANT_ENV),
        "model_sensitive_rmsnorm": 1,
        "non_shuffle_mxfp4_gemm": os.environ.get(NONSHUFFLE_ENV),
    }


def _receipt(status: str, *, failure: str | None = None) -> dict[str, Any]:
    model_inventory = _STATE.get("inventory") or {
        "layer_indices": [], "paired_norm_count": 0, "mxfp4_gateup_count": 0, "ownership_verified": False
    }
    phases = sorted(_STATE["seen_phases"])
    producer_counts = [int(_STATE["producer_calls_by_phase"].get(phase, 0)) for phase in phases]
    consumer_counts = [int(_STATE["consumer_calls_by_phase"].get(phase, 0)) for phase in phases]
    per_observation_calls = TARGET_LAYER_COUNT if phases else 0
    return {
        "schema": SCHEMA,
        "status": status,
        "run_mode": os.environ.get(MODE_ENV),
        "arm": os.environ.get(ARM_ENV),
        "precision": os.environ.get(PRECISION_ENV),
        "elapsed_time_qualification": "none",
        "route": _route_receipt(),
        "model_inventory": model_inventory,
        "dispatch": {
            "producer_api": "aiter.ops.triton.quant.fused_mxfp4_quant.fused_rms_mxfp4_quant",
            "consumer_api": "atom.model_ops.linear.LinearBase.forward/gemm_afp4wfp4",
            "producer_source_sha256": EXPECTED_FUSED_WRAPPER_SHA256,
            "candidate_quant_main_sha256": _STATE.get("quant_main_sha256"),
            "fused_producer_calls_per_observation": per_observation_calls,
            "fused_consumer_calls_per_observation": per_observation_calls,
            "producer_calls_by_phase": dict(zip(phases, producer_counts)),
            "consumer_calls_by_phase": dict(zip(phases, consumer_counts)),
        },
        "observations": list(_STATE["observations"]),
        "failure": failure,
    }


def _write(status: str, *, failure: str | None = None) -> None:
    payload = _receipt(status, failure=failure)
    _atomic_result(payload)
    _append_event({"event": "m64_fusion_observer_receipt_update", "status": status,
                   "pid": os.getpid(), "observation_count": len(payload["observations"]),
                   "phases": [row.get("phase") for row in payload["observations"]],
                   "failure": failure})


def _layer_snapshot(index: int, captured: dict[str, Any]) -> dict[str, Any]:
    return {
        "layer_index": index,
        "producer_dispatch": "public_fused_rms_mxfp4_quant",
        "consumer_dispatch": "public_gemm_afp4wfp4_prequantized",
        "captured": captured,
    }


def _record_fused_call(norm: Any, x: Any, residual: Any, *, fused_op: Any = None):
    quant_main = _STATE["quant_main"]
    original_fused = _STATE["original_fused"]
    context = getattr(_TLS, "capture", None)
    torch = _STATE["torch"]
    index = _STATE["layer_index_by_norm_id"].get(id(norm))
    if index is None:
        raise RuntimeError("fused M64 producer was called by an unowned RMSNorm module")

    if context is None:
        return original_fused(norm, x, residual, fused_op=fused_op)
    if tuple(x.shape) != (TARGET_M, TARGET_K):
        raise RuntimeError(f"unexpected actual fusion input shape at layer {index}: {tuple(x.shape)}")
    if not torch.cuda.is_current_stream_capturing():
        raise RuntimeError("M64 graph capture observer context was entered outside CUDA graph capture")

    # Preserve graph-owned copies of the exact inputs before either path runs.
    x_ref = x.clone()
    residual_ref = residual.clone() if residual is not None else None
    public_result: dict[str, Any] = {}
    public_api = fused_op or _STATE["public_fused_api"]
    if not callable(public_api):
        raise RuntimeError("public fused_rms_mxfp4_quant API is unavailable")

    def recording_public_api(*args, **kwargs):
        if kwargs.get("model_sensitive_rmsnorm") is not True:
            raise RuntimeError("public fused API did not receive model_sensitive_rmsnorm=True")
        if kwargs.get("shuffle") is not False or kwargs.get("inargs") != "triton":
            raise RuntimeError("public fused API invocation differs from the reviewed contract")
        result = public_api(*args, **kwargs)
        public_result["result"] = result
        public_result["api_module"] = getattr(public_api, "__module__", "unknown")
        public_result["api_qualname"] = getattr(public_api, "__qualname__", type(public_api).__qualname__)
        public_result["api_source_sha256"] = _STATE["public_fused_api_source_sha256"]
        return result

    fused_pair, fused_residual = original_fused(norm, x, residual, fused_op=recording_public_api)
    raw = public_result.get("result")
    if not isinstance(raw, tuple) or len(raw) != 4 or not isinstance(raw[0], tuple) or len(raw[0]) != 2:
        raise RuntimeError("public fused producer returned an unrecognized output structure")
    _, fused_norm_bf16, second_norm, raw_fused_residual = raw
    if second_norm is not None or raw_fused_residual is not fused_residual:
        raise RuntimeError("candidate route did not forward the reviewed norm/residual outputs")

    split_forward = _STATE["split_norm_forward"]
    split_result = split_forward(norm, x_ref, residual_ref, None)
    if residual_ref is None:
        split_norm_bf16 = split_result
        split_residual = None
    else:
        if not isinstance(split_result, tuple) or len(split_result) != 2:
            raise RuntimeError("split RMSNorm reference did not return (norm,residual)")
        split_norm_bf16, split_residual = split_result
    split_pair = quant_main.quantize_mxfp4_2d_activation(split_norm_bf16)
    if not isinstance(split_pair, tuple) or len(split_pair) != 2:
        raise RuntimeError("split AITER activation quantizer returned an invalid pair")
    split_payload, split_scales = split_pair

    layer = _STATE["gateup_by_layer"][index]
    linear_module = _STATE["linear_module"]
    split_gemm = _STATE["original_gemm"](
        linear_module, layer, split_payload, split_scales, linear_module.dtypes.bf16
    )
    if getattr(layer, "bias", None) is not None:
        split_gemm = split_gemm + layer.bias

    row = _layer_snapshot(index, {
        "fused_input_bf16": x,
        "fused_input_residual_bf16": residual,
        "split_input_bf16": x_ref,
        "split_input_residual_bf16": residual_ref,
        "norm_weight_bf16": norm.weight,
        "fused_payload": fused_pair[0],
        "fused_scales": fused_pair[1],
        "fused_norm_bf16": fused_norm_bf16,
        "fused_residual_bf16": fused_residual,
        "split_payload": split_payload,
        "split_scales": split_scales,
        "split_norm_bf16": split_norm_bf16,
        "split_residual_bf16": split_residual,
        "split_gateup_gemm_bf16": split_gemm,
        "public_api_module": public_result.get("api_module"),
        "public_api_qualname": public_result.get("api_qualname"),
        "public_api_source_sha256": public_result.get("api_source_sha256"),
        "payload_ptr": int(fused_pair[0].data_ptr()),
        "scale_ptr": int(fused_pair[1].data_ptr()),
        "consumer_seen": False,
        "fused_gateup_gemm_bf16": None,
    })
    context["layers"][index] = row
    context["producer_dispatch_count"] += 1
    return fused_pair, fused_residual


def _bind_consumer_forward(index: int, layer: Any) -> None:
    if getattr(layer.forward, _OBSERVED_MARKER, False):
        return
    original = layer.forward

    @functools.wraps(original)
    def observed(self, x, *args, **kwargs):
        result = original(x, *args, **kwargs)
        context = getattr(_TLS, "capture", None)
        if context is None or tuple(getattr(x, "shape", ())) != (TARGET_M, TARGET_K // 2):
            return result
        x_scale = kwargs.get("x_scale")
        if x_scale is None and args:
            x_scale = args[0]
        if x_scale is None:
            return result
        if not _bind_captured_consumer_pair(context, x, x_scale, result):
            raise RuntimeError(f"layer {index} MXFP4 gate-up received an unowned prequantized pair")
        return result

    setattr(observed, _OBSERVED_MARKER, True)
    layer.forward = types.MethodType(observed, layer)


def _prepare_worker(worker: Any) -> None:
    if _STATE.get("worker_id") is not None:
        raise RuntimeError("M64 observer rejects a duplicate ModelRunner load callback in one process")
    torch = importlib.import_module("torch")
    quant_main = importlib.import_module("lumenrl.engine.inference.atom_patch.quant_main")
    if getattr(quant_main, "_INSTALLED", False) is not True:
        raise RuntimeError("the pinned MXFP4-2D candidate is not installed before model inventory")
    actual_quant_hash = _sha256(Path(quant_main.__file__).resolve(strict=True))
    if actual_quant_hash != EXPECTED_QUANT_MAIN_SHA256:
        raise RuntimeError(f"frozen M64 candidate source drift: {actual_quant_hash}")
    current_fused = getattr(quant_main, "_fused_rms_mxfp4_m64", None)
    if not callable(current_fused):
        raise RuntimeError("candidate M64 fused producer helper is unavailable")
    if getattr(current_fused, _OBSERVED_MARKER, False):
        raise RuntimeError("candidate M64 fused producer was already wrapped; refusing recursive observer install")
    layernorm_module = importlib.import_module("atom.model_ops.layernorm")
    if int(getattr(layernorm_module.envs, "ATOM_USE_MODEL_SENSITIVE_RMSNORM", 0)) != 1:
        raise RuntimeError("effective split RMSNorm mode is not model-sensitive mode 1")
    forward = getattr(layernorm_module.RMSNorm, "forward", None)
    split_forward = getattr(forward, "__wrapped__", None)
    if not callable(split_forward):
        raise RuntimeError("candidate norm wrapper did not preserve the original split RMSNorm")
    linear_module = importlib.import_module("atom.model_ops.linear")
    original_gemm = getattr(quant_main, "_gemm_2d", None)
    if not callable(original_gemm) or not callable(getattr(linear_module, "gemm_afp4wfp4", None)):
        raise RuntimeError("public MXFP4 GEMM consumer is unavailable")

    aiter_fused_module = importlib.import_module("aiter.ops.triton.quant.fused_mxfp4_quant")
    public_fused_api = getattr(aiter_fused_module, "fused_rms_mxfp4_quant", None)
    if not callable(public_fused_api):
        raise RuntimeError("reviewed public AITER fused_rms_mxfp4_quant is unavailable")
    fused_api_hash = _sha256(Path(aiter_fused_module.__file__).resolve(strict=True))
    if fused_api_hash != EXPECTED_FUSED_WRAPPER_SHA256:
        raise RuntimeError(f"public AITER fused wrapper source drift: {fused_api_hash}")
    # Ensure the split quantizer's module imports are settled before graph capture.
    importlib.import_module("aiter.ops.triton.quant")
    inventory = _validate_inventory(worker)
    _STATE.update({"quant_main": quant_main, "linear_module": linear_module,
                   "torch": torch, "public_fused_api": public_fused_api,
                   "public_fused_api_source_sha256": fused_api_hash,
                   "quant_main_sha256": actual_quant_hash,
                   "worker_id": id(worker),
                   "inventory": inventory, "split_norm_forward": split_forward,
                   "original_gemm": original_gemm,
                   "original_fused": quant_main._fused_rms_mxfp4_m64})

    original_fused = _STATE["original_fused"]

    @functools.wraps(original_fused)
    def observed_fused(norm, x, residual, *, fused_op=None):
        return _record_fused_call(norm, x, residual, fused_op=fused_op)

    setattr(observed_fused, _OBSERVED_MARKER, True)
    quant_main._fused_rms_mxfp4_m64 = observed_fused
    for index, layer in _STATE["gateup_by_layer"].items():
        _bind_consumer_forward(index, layer)

    _append_event({"event": "m64_fusion_model_inventory", "pid": os.getpid(),
                   "rank": int(worker.rank), "world_size": int(worker.world_size),
                   "quant_main_sha256": actual_quant_hash,
                   "model_inventory": inventory})
    _write("running")


def _compare_capture(capture: dict[str, Any], phase: str, graph_segments: int) -> dict[str, Any]:
    import torch

    torch.cuda.synchronize()
    layer_rows = []
    for index in range(TARGET_LAYER_COUNT):
        model_row = capture["layers"].get(index)
        if model_row is None:
            raise RuntimeError(f"real B64 ReqGraph capture is missing layer {index}")
        tensors = model_row["captured"]
        if not tensors["consumer_seen"] or tensors["fused_gateup_gemm_bf16"] is None:
            raise RuntimeError(f"layer {index} did not reach the public prequantized gate-up consumer")
        if tensors["fused_residual_bf16"] is None or tensors["split_residual_bf16"] is None:
            raise RuntimeError(f"layer {index} Qwen3 post-attention path did not preserve residual output")
        equality = {
            "payload": _byte_equal(tensors["fused_payload"], tensors["split_payload"], torch),
            "scales": _byte_equal(tensors["fused_scales"], tensors["split_scales"], torch),
            "norm_bf16": _byte_equal(tensors["fused_norm_bf16"], tensors["split_norm_bf16"], torch),
            "residual_bf16": _byte_equal(tensors["fused_residual_bf16"], tensors["split_residual_bf16"], torch),
            "gateup_gemm_bf16": _byte_equal(tensors["fused_gateup_gemm_bf16"], tensors["split_gateup_gemm_bf16"], torch),
        }
        finite = {
            "norm_bf16": _both_finite(tensors["fused_norm_bf16"], tensors["split_norm_bf16"], torch),
            "residual_bf16": _both_finite(tensors["fused_residual_bf16"], tensors["split_residual_bf16"], torch),
            "gateup_gemm_bf16": _both_finite(tensors["fused_gateup_gemm_bf16"], tensors["split_gateup_gemm_bf16"], torch),
        }
        layer_rows.append({"layer_index": index,
                           "producer_dispatch": "public_fused_rms_mxfp4_quant",
                           "consumer_dispatch": "public_gemm_afp4wfp4_prequantized",
                           "producer_api_module": tensors["public_api_module"],
                           "producer_api_source_sha256": tensors["public_api_source_sha256"],
                           "byte_equal": equality, "finite": finite})
    _STATE["producer_calls_by_phase"][phase] = int(capture.get("producer_dispatch_count", 0))
    _STATE["consumer_calls_by_phase"][phase] = int(capture.get("consumer_dispatch_count", 0))
    return {"phase": phase, "graph_type": "ReqGraph", "graph_key": [64, 0],
            "replay_completed": True, "graph_segments": int(graph_segments),
            "capture_id": capture["capture_id"], "layers": layer_rows}


def _graph_methods(graph_cls: type) -> None:
    for name in ("record", "replay"):
        if name not in graph_cls.__dict__:
            continue
        original = getattr(graph_cls, name)
        if getattr(original, _OBSERVED_MARKER, False):
            continue
        if name == "record":
            @functools.wraps(original)
            def record(self, forward, args=(), kwargs=None, key=None, phase=None, *, _original=original):
                call_kwargs = kwargs or {}
                actual_key = self.key(args, call_kwargs) if key is None else key
                if type(self).__name__ != "ReqGraph" or _stable(actual_key) != "[64,0]":
                    return _original(self, forward, args=args, kwargs=kwargs, key=key, phase=phase)
                capture = {"capture_id": f"{os.getpid()}:{id(self)}:{len(_STATE['capture_contexts']) + 1}",
                           "graph_id": id(self), "graph_owner": self, "graph_key": [64, 0],
                           "internal_phase": _stable(phase), "capture_phase": _phase(), "layers": {},
                           "producer_dispatch_count": 0, "consumer_dispatch_count": 0}
                previous = getattr(_TLS, "capture", None)
                _TLS.capture = capture
                try:
                    result = _original(self, forward, args=args, kwargs=kwargs, key=key, phase=phase)
                except BaseException as error:
                    _write("failed", failure=f"ReqGraph capture: {type(error).__name__}: {error}")
                    raise
                finally:
                    _TLS.capture = previous
                if len(capture["layers"]) != TARGET_LAYER_COUNT:
                    failure = f"B64 ReqGraph capture reached {len(capture['layers'])}/36 M64 producer layers"
                    _write("failed", failure=failure)
                    raise RuntimeError(failure)
                if (capture["producer_dispatch_count"] != TARGET_LAYER_COUNT
                        or capture["consumer_dispatch_count"] != TARGET_LAYER_COUNT):
                    failure = (
                        "B64 ReqGraph capture dispatch coverage is incomplete: "
                        f"producer={capture['producer_dispatch_count']} consumer={capture['consumer_dispatch_count']}"
                    )
                    _write("failed", failure=failure)
                    raise RuntimeError(failure)
                _STATE["capture_contexts"][(id(self), _stable(actual_key), _stable(phase))] = capture
                _append_event({"event": "m64_reqgraph_b64_capture", "pid": os.getpid(),
                               "capture_id": capture["capture_id"], "phase": capture["capture_phase"],
                               "layer_count": len(capture["layers"]),
                               "producer_dispatch_count": capture["producer_dispatch_count"],
                               "consumer_dispatch_count": capture["consumer_dispatch_count"]})
                return result
            wrapped = record
        else:
            @functools.wraps(original)
            def replay(self, args=(), kwargs=None, key=None, phase=None, *, _original=original):
                call_kwargs = kwargs or {}
                actual_key = self.key(args, call_kwargs) if key is None else key
                result = _original(self, args=args, kwargs=kwargs, key=key, phase=phase)
                if type(self).__name__ != "ReqGraph" or _stable(actual_key) != "[64,0]":
                    return result
                request_phase = _phase()
                match = _TIMED_PHASE_RE.fullmatch(request_phase)
                if match is None or request_phase in _STATE["seen_phases"]:
                    return result
                capture = _STATE["capture_contexts"].get((id(self), _stable(actual_key), _stable(phase)))
                if capture is None:
                    failure = f"actual {request_phase} ReqGraph B64 replay has no observer-owned capture"
                    _write("failed", failure=failure)
                    raise RuntimeError(failure)
                bucket = getattr(self, "_buckets", {}).get((phase, actual_key))
                if not isinstance(bucket, tuple) or not bucket:
                    failure = "ReqGraph B64 replay returned without a readable graph bucket"
                    _write("failed", failure=failure)
                    raise RuntimeError(failure)
                segments = int(getattr(bucket[0], "num_segments", 0))
                if segments <= 0:
                    failure = "ReqGraph B64 replay bucket contains no completed graph segments"
                    _write("failed", failure=failure)
                    raise RuntimeError(failure)
                try:
                    observation = _compare_capture(capture, request_phase, segments)
                    _STATE["observations"].append(observation)
                    _STATE["seen_phases"].add(request_phase)
                    _write("running")
                    byte_mismatch = any(
                        not value for layer in observation["layers"] for value in layer["byte_equal"].values()
                    )
                    nonfinite = any(
                        not value for layer in observation["layers"] for value in layer["finite"].values()
                    )
                    if byte_mismatch or nonfinite:
                        reason = "bitwise mismatch" if byte_mismatch else "non-finite output"
                        _write("failed", failure=f"{reason} in {request_phase}")
                        raise RuntimeError(f"M64 split/fused {reason} in {request_phase}")
                    _append_event({"event": "m64_reqgraph_b64_replay_compared", "pid": os.getpid(),
                                   "phase": request_phase, "graph_segments": segments,
                                   "layer_count": len(observation["layers"]),
                                   "all_byte_equal": True})
                    if len(_STATE["seen_phases"]) == 1:
                        _write("complete")
                except BaseException as error:
                    if not isinstance(error, RuntimeError) or not any(
                        marker in str(error) for marker in ("bitwise mismatch", "non-finite output")
                    ):
                        _write("failed", failure=f"replay comparison: {type(error).__name__}: {error}")
                    raise
                return result
            wrapped = replay
        setattr(wrapped, _OBSERVED_MARKER, True)
        setattr(graph_cls, name, wrapped)


def _wrap_region_graph(module: Any) -> None:
    if getattr(module, _REGION_MODULE_MARKER, False):
        return
    source_hash = _verify_module_source(module, "region_graph")
    token = getattr(module, "TokenGraph", None)
    req = getattr(module, "ReqGraph", None)
    if not isinstance(token, type) or not isinstance(req, type) or not issubclass(req, token):
        raise RuntimeError("pinned ATOM region_graph lacks its ReqGraph/TokenGraph hierarchy")
    _graph_methods(token)
    _graph_methods(req)
    setattr(module, _REGION_MODULE_MARKER, True)
    _append_event({"event": "m64_fusion_graph_observer_installed", "pid": os.getpid(),
                   "region_graph_source_sha256": source_hash,
                   "graph_types": ["TokenGraph", "ReqGraph"]})


def _wrap_model_runner(module: Any) -> None:
    if getattr(module, _RUNNER_MODULE_MARKER, False):
        return
    source_hash = _verify_module_source(module, "model_runner")
    cls = getattr(module, "ModelRunner", None)
    original = getattr(cls, "_build_and_load_model", None) if isinstance(cls, type) else None
    if not callable(original):
        raise RuntimeError("pinned ModelRunner lacks _build_and_load_model")
    if getattr(original, _OBSERVED_MARKER, False):
        return

    @functools.wraps(original)
    def observed(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        _prepare_worker(self)
        _append_event({"event": "m64_fusion_model_runner_loaded", "pid": os.getpid(),
                       "model_runner_source_sha256": source_hash})
        return result

    setattr(observed, _OBSERVED_MARKER, True)
    cls._build_and_load_model = observed
    setattr(module, _RUNNER_MODULE_MARKER, True)


def _chain_pair_callback(pair: Any, function_name: str, own_wrapper: Any, module_marker: str) -> None:
    current = getattr(pair, function_name, None)
    if not callable(current):
        raise RuntimeError(f"precision-pair observer lacks {function_name}")
    if getattr(current, _OBSERVED_MARKER, False):
        return

    @functools.wraps(current)
    def chained(module, *, _original=current, _own=own_wrapper, _marker=module_marker):
        if getattr(module, _marker, False):
            return None
        result = _original(module)
        _own(module)
        setattr(module, _marker, True)
        return result

    setattr(chained, _OBSERVED_MARKER, True)
    setattr(pair, function_name, chained)


def _chain_precision_pair_wrappers() -> Any:
    """Extend the already-installed precision observer instead of adding a second finder.

    Both observers need the same two module hooks. Chaining the existing
    observer callbacks avoids recursive delegation between overlapping finders
    and preserves Lumen's original import order.
    """
    pair = importlib.import_module("precision_pair_observer")
    for function_name, own_wrapper, module_marker in (("_wrap_region_graph", _wrap_region_graph, _REGION_MODULE_MARKER),
                                                       ("_wrap_model_runner", _wrap_model_runner, _RUNNER_MODULE_MARKER)):
        _chain_pair_callback(pair, function_name, own_wrapper, module_marker)

    pair_finder = next((finder for finder in sys.meta_path
                        if getattr(finder, "_native_precision_pair_delegating_observer_v1", False)), None)
    if pair_finder is None:
        pair.install()
        pair_finder = next((finder for finder in sys.meta_path
                            if getattr(finder, "_native_precision_pair_delegating_observer_v1", False)), None)
    if pair_finder is None:
        raise RuntimeError("precision-pair delegating import observer is not installed")
    if "atom.utils.region_graph" in sys.modules:
        pair._wrap_region_graph(sys.modules["atom.utils.region_graph"])
    if "atom.model_engine.model_runner" in sys.modules:
        pair._wrap_model_runner(sys.modules["atom.model_engine.model_runner"])
    return pair


def _validate_install_environment() -> tuple[Path, Path, Path]:
    if os.environ.get(ENABLE_ENV) != "1":
        raise RuntimeError("M64 observer install requested without M64_FUSION_OBSERVER=1")
    if os.environ.get(MODE_ENV) != "verify":
        raise RuntimeError("M64 observer is only valid in RUN_MODE=verify")
    expected_env = {
        ARM_ENV: "B1", PRECISION_ENV: "mxfp4", FUSED_ENV: "1", PREQUANT_ENV: "1",
        MODEL_SENSITIVE_ENV: "1", NONSHUFFLE_ENV: "1",
    }
    mismatch = {key: (value, os.environ.get(key)) for key, value in expected_env.items()
                if os.environ.get(key) != value}
    if mismatch:
        raise RuntimeError(f"M64 observer route environment mismatch: {mismatch}")
    root = Path(os.environ.get(ROOT_ENV, "")).resolve(strict=True)
    if root != Path(__file__).resolve().parent:
        raise RuntimeError("M64 observer imported from a different directory than its root pin")
    event_dir_text = os.environ.get(EVENT_DIR_ENV, "")
    result_text = os.environ.get(RESULT_ENV, "")
    phase_text = os.environ.get(PHASE_ENV, "")
    if not event_dir_text or not result_text or not phase_text:
        raise RuntimeError("M64 event/result/model-gate phase paths are required")
    event_dir = Path(event_dir_text)
    result = Path(result_text)
    phase = Path(phase_text)
    if root in event_dir.resolve().parents or root == event_dir.resolve():
        raise RuntimeError("M64 event output must be outside the read-only observer package")
    event_dir.mkdir(parents=True, exist_ok=True)
    result.parent.mkdir(parents=True, exist_ok=True)
    if not event_dir.is_dir() or not os.access(event_dir, os.W_OK) or not os.access(result.parent, os.W_OK):
        raise RuntimeError("M64 observer event and result locations must be writable")
    return root, event_dir.resolve(), result.resolve()


def install() -> bool:
    """Install the fail-closed verify observer; no GPU operation runs here."""
    if os.environ.get(ENABLE_ENV) != "1":
        return False
    _validate_install_environment()
    _read_source_pin("region_graph")
    _read_source_pin("model_runner")
    pid = os.getpid()
    with _LOCK:
        if _STATE["pid"] != pid:
            _STATE.update(pid=pid, capture_contexts={}, seen_phases=set(), observations=[],
                          producer_calls_by_phase={}, consumer_calls_by_phase={})
        _chain_precision_pair_wrappers()
        if pid not in _INSTALL_PIDS:
            _INSTALL_PIDS.add(pid)
            _append_event({"event": "m64_fusion_observer_installed", "pid": pid,
                           "run_mode": os.environ[MODE_ENV],
                           "event_dir": str(Path(os.environ[EVENT_DIR_ENV]).resolve()),
                           "result_path": str(Path(os.environ[RESULT_ENV]).resolve()),
                           "comparison_policy": "first real timed B64 replay in each frozen context"})
    return True


def snapshot() -> dict[str, Any]:
    """Return only the bounded aggregate receipt, never tensor data."""
    return _receipt("complete" if len(_STATE["seen_phases"]) == 1 else "running")
