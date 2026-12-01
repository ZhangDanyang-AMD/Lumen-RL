"""Read-only runtime receipts for the native BF16/MXFP4 precision pair.

This observer records graph activity by request phase, actual model storage,
and successful public SHM weight-update return counts.  It never reads tensor
values, never changes model weights, and never imports a candidate startup
adapter.  The only code imported from the candidate directory is its pinned,
formula-checked ``native_inventory`` module.
"""

from __future__ import annotations

import atexit
import functools
import hashlib
import importlib
import importlib.util
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Mapping


ROOT_ENV = "NATIVE_PRECISION_PAIR_ROOT"
EVENTS_ENV = "NATIVE_MXFP4_MODEL_GATE_EVENTS"
PHASE_ENV = "NATIVE_MXFP4_MODEL_GATE_PHASE_FILE"
CALLER_ROOT_ENV = "NATIVE_MXFP4_CALLER_ROOT"
MODEL_GATE_ROOT_ENV = "NATIVE_MXFP4_MODEL_GATE_ROOT"
PRECISION_ENV = "NATIVE_PRECISION_PAIR_PRECISION"
ARM_ENV = "NATIVE_MXFP4_FIXED_WORKLOAD_ARM"

_EVENT_LOCK = threading.Lock()
_PHASE_LOCK = threading.Lock()
_PHASE_CACHE: dict[str, Any] = {"path": None, "stamp": None, "value": "unmarked"}
_FINDER: "_DelegatingObserverFinder | None" = None
_INSTALL_LOCK = threading.RLock()
_INSTALL_PIDS: set[int] = set()
_GRAPH_LOCK = threading.RLock()
_GRAPH_STATE: dict[str, Any] = {
    "pid": None,
    "phase": None,
    "counters": {},
    "atexit_pids": set(),
}
_TRUSTED_INVENTORY: dict[str, Any] | None = None
_SOURCE_PINS: dict[str, str] | None = None
_OBSERVED_MARKER = "_native_precision_pair_observer_v1"
_WEIGHT_SYNC_ATTR = "_native_precision_pair_weight_sync_state_v1"


def _record(payload: dict[str, Any]) -> None:
    """Append one bounded JSON event using one O_APPEND write."""
    path_text = os.environ.get(EVENTS_ENV)
    if not path_text:
        raise RuntimeError(f"{EVENTS_ENV} is required for precision-pair receipts")
    path = Path(path_text)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    with _EVENT_LOCK:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            written = os.write(descriptor, line)
            if written != len(line):
                raise RuntimeError("short append while writing precision-pair event")
        finally:
            os.close(descriptor)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _load_source_pins() -> dict[str, str]:
    global _SOURCE_PINS
    if _SOURCE_PINS is not None:
        return _SOURCE_PINS
    gate_root = Path(os.environ[MODEL_GATE_ROOT_ENV]).resolve(strict=True)
    manifest_path = (gate_root / "gate_manifest.json").resolve(strict=True)
    if not manifest_path.is_relative_to(gate_root):
        raise RuntimeError("model-gate source manifest escaped its pinned package root")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "native-mxfp4-real-model-gate-v2":
        raise RuntimeError("unsupported pinned model-gate source manifest")
    source_hashes = manifest.get("source_sha256")
    if not isinstance(source_hashes, dict):
        raise RuntimeError("pinned model-gate manifest lacks source hashes")
    required = ("region_graph", "model_runner", "weight_updater")
    pins = {name: source_hashes.get(name) for name in required}
    for name, digest in pins.items():
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise RuntimeError(f"model-gate source manifest has no valid {name} SHA-256")
    _SOURCE_PINS = pins
    return pins


def _verify_imported_module(module: Any, source_key: str) -> str:
    expected = _load_source_pins()[source_key]
    source_text = getattr(module, "__file__", None)
    if not source_text:
        raise RuntimeError(f"imported {source_key} module has no __file__")
    source = Path(source_text).resolve(strict=True)
    actual = _sha256_bytes(source.read_bytes())
    if actual != expected:
        raise RuntimeError(
            f"imported {source_key} source hash mismatch: {actual} != {expected}"
        )
    return actual


def _phase() -> str:
    """Read a small marker only when its stat stamp changes."""
    marker = os.environ.get(PHASE_ENV)
    if not marker:
        return "unmarked"
    path = Path(marker)
    try:
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        cache_key = str(path)
        with _PHASE_LOCK:
            if _PHASE_CACHE["path"] == cache_key and _PHASE_CACHE["stamp"] == stamp:
                return str(_PHASE_CACHE["value"])
            value = path.read_text(encoding="utf-8").strip() or "unmarked"
            _PHASE_CACHE.update(path=cache_key, stamp=stamp, value=value)
            return value
    except FileNotFoundError:
        with _PHASE_LOCK:
            _PHASE_CACHE.update(path=str(path), stamp=None, value="unmarked")
        return "unmarked"


def _json_safe(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return f"<{type(value).__module__}.{type(value).__qualname__}>"


def _stable_key(value: Any) -> str:
    return json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"))


def _flush_graph_phase_locked() -> dict[str, Any] | None:
    phase = _GRAPH_STATE.get("phase")
    counters = _GRAPH_STATE.get("counters") or {}
    if phase is None or not counters:
        _GRAPH_STATE["phase"] = None
        _GRAPH_STATE["counters"] = {}
        return None
    rows = []
    for (_graph_type, key_text, graph_phase), value in sorted(
        counters.items(), key=lambda item: (item[0][0], item[0][1], str(item[0][2]))
    ):
        rows.append(
            {
                "graph_type": _graph_type,
                "key": json.loads(key_text),
                "graph_phase": graph_phase,
                "capture_count": int(value["capture_count"]),
                "replay_count": int(value["replay_count"]),
                "segments": int(value["segments"]),
            }
        )
    payload = {
        "event": "precision_pair_graph_phase_summary",
        "pid": int(_GRAPH_STATE["pid"]),
        "phase": str(phase),
        "counters": rows,
    }
    _GRAPH_STATE["phase"] = None
    _GRAPH_STATE["counters"] = {}
    return payload


def _flush_graph_phase() -> None:
    with _GRAPH_LOCK:
        if _GRAPH_STATE.get("pid") != os.getpid():
            return
        payload = _flush_graph_phase_locked()
    if payload is not None:
        _record(payload)


def flush_current_graph_phase() -> None:
    """Flush the current phase synchronously when a caller needs a receipt.

    The runner should still enter ``diagnostic_flush`` and issue a real short
    generate call after its final timed request.  The phase change flushes the
    prior phase in each EngineCore process; this function is an additional
    bounded flush hook for the process that owns the driver.
    """
    _flush_graph_phase()


def _register_graph_atexit(pid: int) -> None:
    if pid in _GRAPH_STATE["atexit_pids"]:
        return
    _GRAPH_STATE["atexit_pids"].add(pid)
    atexit.register(_flush_graph_phase)


def _graph_event(operation: str, graph: Any, key: Any, internal_phase: Any) -> None:
    pid = os.getpid()
    phase = _phase()
    graph_type = type(graph).__name__
    key_value = _json_safe(key)
    graph_phase = _json_safe(internal_phase)
    segment_count = 0
    if graph_type == "ReqGraph" and key_value == [64, 0]:
        try:
            entry = graph._buckets.get((internal_phase, key))
        except (AttributeError, TypeError) as exc:
            raise RuntimeError("ReqGraph B64 bucket metadata is unavailable") from exc
        if entry is None or not isinstance(entry, tuple) or not entry:
            raise RuntimeError("ReqGraph B64 record/replay completed without a bucket")
        segments = getattr(entry[0], "num_segments", 0)
        segment_count = int(segments)
        if segment_count <= 0:
            raise RuntimeError("ReqGraph B64 bucket has no completed graph segments")
    with _GRAPH_LOCK:
        if _GRAPH_STATE.get("pid") != pid:
            # A forked EngineCore must not flush the parent's inherited counts.
            _GRAPH_STATE.update(pid=pid, phase=None, counters={}, atexit_pids=set())
        _register_graph_atexit(pid)
        previous = _flush_graph_phase_locked() if _GRAPH_STATE.get("phase") not in (None, phase) else None
        if _GRAPH_STATE.get("phase") is None:
            _GRAPH_STATE["phase"] = phase
        counter_key = (graph_type, _stable_key(key_value), _stable_key(graph_phase))
        counter = _GRAPH_STATE["counters"].setdefault(
            counter_key, {"capture_count": 0, "replay_count": 0, "segments": 0}
        )
        counter[f"{operation}_count"] += 1
        counter["segments"] = max(int(counter["segments"]), segment_count)
    if previous is not None:
        _record(previous)


def _wrap_graph_class(graph_cls: type) -> None:
    for method_name in ("record", "replay"):
        # ReqGraph inherits these from TokenGraph in the pinned source.  Wrap
        # only methods the class owns, avoiding double-counting that subclass.
        if method_name not in graph_cls.__dict__:
            continue
        original = getattr(graph_cls, method_name)
        if getattr(original, _OBSERVED_MARKER, False):
            continue
        if method_name == "record":
            @functools.wraps(original)
            def observed(self, forward, args=(), kwargs=None, key=None, phase=None, *, _original=original):
                call_kwargs = kwargs or {}
                actual_key = self.key(args, call_kwargs) if key is None else key
                result = _original(self, forward, args=args, kwargs=kwargs, key=key, phase=phase)
                _graph_event("capture", self, actual_key, phase)
                return result
        else:
            @functools.wraps(original)
            def observed(self, args=(), kwargs=None, key=None, phase=None, *, _original=original):
                call_kwargs = kwargs or {}
                actual_key = self.key(args, call_kwargs) if key is None else key
                result = _original(self, args=args, kwargs=kwargs, key=key, phase=phase)
                _graph_event("replay", self, actual_key, phase)
                return result
        setattr(observed, _OBSERVED_MARKER, True)
        setattr(graph_cls, method_name, observed)


def _install_generation_a_reqgraph_writer(module: Any) -> bool:
    """Install the private ReqGraph receipt writer for generation A workers only."""
    if os.environ.get("TRIAD_MODE") != "generation":
        return False

    adapter_root_value = os.environ.get("TRIAD_ATOM_ADAPTER_ROOT")
    run_id = os.environ.get("TRIAD_RUN_ID")
    private_root_value = os.environ.get("TRIAD_PRIVATE_ROOT")
    receipt_dir_value = os.environ.get("LUMEN_MX_LOGPROB_TRIAD_GRAPH_RECEIPT_DIR")
    region_hash = os.environ.get("LUMEN_MX_LOGPROB_TRIAD_EXPECTED_REGION_GRAPH_SHA256")
    if not adapter_root_value or not run_id or not private_root_value or not receipt_dir_value:
        raise RuntimeError("generation A ReqGraph receipts lack their pinned run paths")
    if len(region_hash or "") != 64 or any(char not in "0123456789abcdef" for char in region_hash or ""):
        raise RuntimeError("generation A ReqGraph receipts lack the pinned region_graph SHA-256")
    if run_id in {".", ".."} or any(
        char not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-"
        for char in run_id
    ):
        raise RuntimeError("generation A ReqGraph run_id is not a simple path component")

    private_root = Path(private_root_value).resolve(strict=True)
    receipt_dir = Path(receipt_dir_value).resolve(strict=True)
    expected_dir = (private_root / run_id / "graph-receipts").resolve(strict=True)
    if receipt_dir != expected_dir or not receipt_dir.is_relative_to(private_root):
        raise RuntimeError("generation A ReqGraph receipt directory differs from the run-private path")

    adapter_root = Path(adapter_root_value).resolve(strict=True)
    if str(adapter_root) not in sys.path:
        sys.path.insert(0, str(adapter_root))
    adapter = importlib.import_module("atom_teacher_forced_b1")
    if Path(adapter.__file__).resolve().parent != adapter_root:
        raise RuntimeError("generation A ReqGraph adapter import escaped its pinned root")
    install = getattr(adapter, "install_req_graph_observer", None)
    if not callable(install):
        raise RuntimeError("generation A ReqGraph receipt writer is unavailable")
    if install(
        module,
        receipt_dir=receipt_dir,
        run_id=run_id,
        serving_graph_size=64,
        expected_source_sha256=region_hash,
    ) is not True:
        raise RuntimeError("generation A ReqGraph receipt writer did not install")
    return True


def _wrap_region_graph(module: Any) -> None:
    source_hash = _verify_imported_module(module, "region_graph")
    token_graph = getattr(module, "TokenGraph", None)
    req_graph = getattr(module, "ReqGraph", None)
    if not isinstance(token_graph, type) or not isinstance(req_graph, type):
        raise RuntimeError("pinned atom.utils.region_graph lacks TokenGraph/ReqGraph")
    if not issubclass(req_graph, token_graph):
        raise RuntimeError("pinned ReqGraph no longer derives from TokenGraph")
    _wrap_graph_class(token_graph)
    _wrap_graph_class(req_graph)
    _install_generation_a_reqgraph_writer(module)
    _record(
        {
            "event": "precision_pair_graph_observer_installed",
            "pid": os.getpid(),
            "region_graph_source_sha256": source_hash,
            "graph_types": ["TokenGraph", "ReqGraph"],
        }
    )


def _load_trusted_inventory() -> dict[str, Any]:
    global _TRUSTED_INVENTORY
    if _TRUSTED_INVENTORY is not None:
        return _TRUSTED_INVENTORY
    candidate_root = Path(os.environ[CALLER_ROOT_ENV]).resolve(strict=True)
    source = (candidate_root / "native_inventory.py").resolve(strict=True)
    inventory_path = (candidate_root / "native_model_inventory.json").resolve(strict=True)
    if not source.is_relative_to(candidate_root) or not inventory_path.is_relative_to(candidate_root):
        raise RuntimeError("trusted inventory path escaped the pinned candidate data directory")
    spec = importlib.util.spec_from_file_location(
        "_native_precision_pair_trusted_inventory", source
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load pinned native_inventory module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    inventory = module.load_trusted_inventory(inventory_path)
    if len(inventory.get("target_names", ())) != 144 or len(
        inventory.get("selected_layer_names", ())
    ) != 72:
        raise RuntimeError("trusted Qwen3-8B inventory has unexpected target counts")
    _TRUSTED_INVENTORY = inventory
    return inventory


def _dtype_name(tensor: Any) -> str:
    return str(getattr(tensor, "dtype", "unknown"))


def _shape(tensor: Any) -> list[int]:
    shape = getattr(tensor, "shape", None)
    if shape is None:
        return []
    return [int(value) for value in shape]


def _storage_bytes(tensor: Any) -> int:
    numel = getattr(tensor, "numel", None)
    element_size = getattr(tensor, "element_size", None)
    if not callable(numel) or not callable(element_size):
        raise RuntimeError("live model parameter does not expose storage-size metadata")
    return int(numel()) * int(element_size())


def _param_version(tensor: Any) -> int | None:
    try:
        value = getattr(tensor, "_version", None)
    except (AttributeError, RuntimeError):
        # Inference tensors can reject version access; version is diagnostic
        # only and is never part of the precision/refit acceptance gate.
        return None
    return int(value) if isinstance(value, int) else None


def _module_prefix(module_name: str, layer: Any) -> str:
    prefix = getattr(layer, "prefix", None)
    if isinstance(prefix, str) and prefix:
        return prefix
    return module_name


def _collect_worker_inventory(worker: Any) -> dict[str, Any]:
    inventory = _load_trusted_inventory()
    model = getattr(worker, "model", None)
    named_modules = getattr(model, "named_modules", None)
    if not callable(named_modules):
        raise RuntimeError("real ModelRunner did not expose named_modules")

    by_prefix: dict[str, Any] = {}
    named: list[tuple[str, Any]] = []
    for raw_name, module in named_modules():
        module_name = str(raw_name)
        prefix = _module_prefix(module_name, module)
        if prefix in by_prefix and by_prefix[prefix] is not module:
            raise RuntimeError(f"duplicate live model module prefix: {prefix}")
        by_prefix[prefix] = module
        named.append((module_name, module))

    expected_target_names = list(inventory["target_names"])
    expected_selected_names = list(inventory["selected_layer_names"])
    modules = []
    quantized_count = 0
    for target_name in expected_target_names:
        if not target_name.endswith(".weight"):
            raise RuntimeError("trusted target inventory contains a non-weight entry")
        prefix = target_name[: -len(".weight")]
        layer = by_prefix.get(prefix)
        if layer is None:
            raise RuntimeError(f"live ModelRunner is missing trusted target module {prefix}")
        weight = getattr(layer, "weight", None)
        if weight is None:
            raise RuntimeError(f"live ModelRunner target has no weight parameter: {prefix}")
        scale = getattr(layer, "weight_scale", None)
        is_mxfp4 = getattr(layer, "mxfp4_2d", False) is True
        quantized_count += int(is_mxfp4)
        dtype = _dtype_name(weight)
        itemsize = int(weight.element_size())
        packed = bool(
            is_mxfp4
            and itemsize == 1
            and "float4_e2m1fn_x2" in dtype.lower()
        )
        row = {
            "name": target_name,
            "weight_dtype": dtype,
            "weight_shape": _shape(weight),
            "weight_storage_bytes": _storage_bytes(weight),
            "weight_version": _param_version(weight),
            "mxfp4_2d": bool(is_mxfp4),
            "weight_packed": packed,
            "scale_present": scale is not None,
            "scale_dtype": _dtype_name(scale) if scale is not None else None,
            "scale_shape": _shape(scale) if scale is not None else [],
            "scale_storage_bytes": _storage_bytes(scale) if scale is not None else 0,
            "scale_version": _param_version(scale) if scale is not None else None,
        }
        modules.append(row)

    selected = list(expected_selected_names)
    if len(modules) != 144 or len(selected) != 72:
        raise RuntimeError("trusted target inventory cardinality changed")
    precision = os.environ.get(PRECISION_ENV)
    arm = os.environ.get(ARM_ENV)
    expected_precision = {"A1": "bf16", "A2": "bf16", "B1": "mxfp4", "B2": "mxfp4"}.get(arm)
    if precision not in ("bf16", "mxfp4") or precision != expected_precision:
        raise RuntimeError(f"arm/precision mismatch in worker inventory: {arm!r}/{precision!r}")

    if precision == "bf16":
        for row in modules:
            if row["mxfp4_2d"] or "bfloat16" not in row["weight_dtype"].lower():
                raise RuntimeError(f"BF16 worker contains non-BF16/quantized target: {row['name']}")
        if quantized_count != 0:
            raise RuntimeError("BF16 worker has MXFP4-2D targets")
    else:
        for row in modules:
            if (
                not row["mxfp4_2d"]
                or not row["weight_packed"]
                or row["scale_storage_bytes"] <= 0
            ):
                raise RuntimeError(f"MXFP4 worker target lacks packed FP4 weight/scales: {row['name']}")
        if quantized_count != 144:
            raise RuntimeError(f"MXFP4 worker has {quantized_count} quantized targets, expected 144")

    head_candidates = []
    for module_name, module in named:
        prefix = _module_prefix(module_name, module)
        if prefix == "lm_head" or prefix.endswith(".lm_head"):
            weight = getattr(module, "weight", None)
            if weight is not None:
                head_candidates.append((prefix, module, weight))
    if len(head_candidates) != 1:
        raise RuntimeError(f"expected one live lm_head weight, found {len(head_candidates)}")
    head_name, head_module, head_weight = head_candidates[0]
    head_is_mxfp4 = getattr(head_module, "mxfp4_2d", False) is True
    head_dtype = _dtype_name(head_weight)
    if head_is_mxfp4 or "bfloat16" not in head_dtype.lower():
        raise RuntimeError("live lm_head must remain unquantized BF16")
    lm_head = {
        "name": head_name + ".weight",
        "mxfp4_2d": False,
        "weight_dtype": head_dtype,
        "weight_shape": _shape(head_weight),
        "weight_storage_bytes": _storage_bytes(head_weight),
        "weight_version": _param_version(head_weight),
    }
    return {
        "status": "complete",
        "arm": arm,
        "precision": precision,
        "target_names": expected_target_names,
        "selected_layer_names": selected,
        "precision_quantized_module_count": quantized_count,
        "modules": modules,
        "lm_head": lm_head,
        "version_fields_are_diagnostic_only": True,
    }


def _record_model_inventory(worker: Any, model_runner_source_sha256: str) -> None:
    world_size = int(getattr(worker, "world_size", -1))
    rank = int(getattr(worker, "rank", -1))
    if world_size != 1 or rank != 0:
        raise RuntimeError(f"precision-pair observer requires TP1 rank0 worker, got {rank}/{world_size}")
    config = getattr(worker, "config", None)
    model_path = str(getattr(config, "model", ""))
    if not model_path:
        raise RuntimeError("ModelRunner config does not expose its model path")
    model_config = (Path(model_path) / "config.json").resolve(strict=True)
    config_hash = _sha256_bytes(model_config.read_bytes())
    model = getattr(worker, "model", None)
    _record(
        {
            "event": "precision_pair_worker_startup",
            "pid": os.getpid(),
            "rank": rank,
            "world_size": world_size,
            "model_config_sha256": config_hash,
            "model_runner_source_sha256": model_runner_source_sha256,
            "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
            "worker_inventory": _collect_worker_inventory(worker),
        }
    )


def _wrap_model_runner(module: Any) -> None:
    source_hash = _verify_imported_module(module, "model_runner")
    runner_class = getattr(module, "ModelRunner", None)
    if not isinstance(runner_class, type):
        raise RuntimeError("pinned atom.model_engine.model_runner lacks ModelRunner")
    original = getattr(runner_class, "_build_and_load_model", None)
    if not callable(original):
        raise RuntimeError("pinned ModelRunner lacks _build_and_load_model")
    if getattr(original, _OBSERVED_MARKER, False):
        _install_triad_b_adapter_if_ready(module)
        return

    @functools.wraps(original)
    def observed(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        _record_model_inventory(self, source_hash)
        return result

    setattr(observed, _OBSERVED_MARKER, True)
    runner_class._build_and_load_model = observed
    _install_triad_b_adapter_if_ready(module)


def _install_triad_b_adapter_if_ready(module: Any) -> None:
    """Install B after the precision observer has wrapped the real ModelRunner.

    The controller may import ModelRunner before generation_driver creates the
    B schedule environment. In that case the driver's post-setup dispatcher
    calls install() again, and this function attaches the B hooks to the cached
    module. Ray/vLLM workers inherit the completed schedule environment and
    attach the same hook during their normal observed ModelRunner import.
    """
    if os.environ.get("TRIAD_MODE") != "teacher-forced":
        return
    if not os.environ.get("LUMEN_MX_LOGPROB_TRIAD_B_CONFIG"):
        return
    adapter_root_value = os.environ.get("TRIAD_ATOM_ADAPTER_ROOT")
    if not adapter_root_value:
        raise RuntimeError("TRIAD_ATOM_ADAPTER_ROOT is required for the B ModelRunner hook")
    adapter_root = Path(adapter_root_value).resolve(strict=True)
    if not (adapter_root / "atom_teacher_forced_b1.py").is_file():
        raise RuntimeError("pinned B adapter is absent from TRIAD_ATOM_ADAPTER_ROOT")
    if str(adapter_root) not in sys.path:
        sys.path.insert(0, str(adapter_root))
    adapter = importlib.import_module("atom_teacher_forced_b1")
    if Path(adapter.__file__).resolve().parent != adapter_root:
        raise RuntimeError("ATOM B adapter import escaped its pinned package root")
    if adapter.install_model_runner_diagnostic(module) is not True:
        raise RuntimeError("ATOM B ModelRunner diagnostic did not install")


def _bucket_summary(bucket_meta: Any) -> dict[str, Any]:
    if not isinstance(bucket_meta, Mapping):
        raise RuntimeError("update_weights_from_shm bucket_meta must be a mapping")
    names = sorted(str(name) for name in bucket_meta.keys())
    total_nbytes = 0
    for value in bucket_meta.values():
        if isinstance(value, Mapping):
            nbytes = value.get("nbytes")
            if isinstance(nbytes, int) and not isinstance(nbytes, bool) and nbytes >= 0:
                total_nbytes += nbytes
    return {
        "bucket_meta_key_count": len(names),
        "bucket_meta_key_sha256": _sha256_bytes("\n".join(names).encode("utf-8")),
        "bucket_meta_nbytes_sum": total_nbytes,
    }


def _wrap_weight_updater(module: Any) -> None:
    source_hash = _verify_imported_module(module, "weight_updater")
    updater_class = getattr(module, "WeightUpdaterMixin", None)
    if not isinstance(updater_class, type):
        raise RuntimeError("pinned atom.rollout.weight_updater lacks WeightUpdaterMixin")
    original = getattr(updater_class, "update_weights_from_shm", None)
    if not callable(original):
        raise RuntimeError("WeightUpdaterMixin lacks update_weights_from_shm")
    if getattr(original, _OBSERVED_MARKER, False):
        return

    @functools.wraps(original)
    def observed(self, shm_name, bucket_meta, is_last=True):
        if not isinstance(is_last, bool):
            raise RuntimeError("update_weights_from_shm is_last must be a bool")
        bucket = _bucket_summary(bucket_meta)
        # Do not depend on Parameter._version: the pinned updater copies with
        # param.data.copy_, which can leave that diagnostic counter unchanged.
        updated = original(self, shm_name, bucket_meta, is_last=is_last)
        if not isinstance(updated, int) or isinstance(updated, bool) or updated < 0:
            raise RuntimeError("update_weights_from_shm returned an invalid updated count")

        lock = getattr(self, "_native_precision_pair_weight_sync_lock_v1", None)
        if lock is None:
            lock = threading.RLock()
            setattr(self, "_native_precision_pair_weight_sync_lock_v1", lock)
        with lock:
            state = getattr(self, _WEIGHT_SYNC_ATTR, None)
            if state is None:
                state = {
                    "updated_parameter_count": 0,
                    "bucket_update_counts": [],
                    "transport_method": "update_weights_from_shm",
                    "weight_updater_source_sha256": source_hash,
                }
                setattr(self, _WEIGHT_SYNC_ATTR, state)
            state["updated_parameter_count"] += int(updated)
            state["bucket_update_counts"].append(
                {
                    "is_last": is_last,
                    "updated_parameter_count": int(updated),
                    **bucket,
                }
            )
            if is_last:
                worker_rank = int(getattr(self, "rank", -1))
                payload = {
                    "event": "precision_pair_weight_sync_complete",
                    "status": "complete",
                    "pid": os.getpid(),
                    "rank": worker_rank,
                    "transport_method": "update_weights_from_shm",
                    "method_counts": {
                        "update_weights_from_shm": len(state["bucket_update_counts"])
                    },
                    "worker_update_completions": 1,
                    "updated_parameter_count": int(state["updated_parameter_count"]),
                    "bucket_update_counts": {
                        "bucket_count": len(state["bucket_update_counts"]),
                        "updated_parameter_count_by_bucket": [
                            int(row["updated_parameter_count"])
                            for row in state["bucket_update_counts"]
                        ],
                        "bucket_meta_key_count_by_bucket": [
                            int(row["bucket_meta_key_count"])
                            for row in state["bucket_update_counts"]
                        ],
                        "bucket_meta_key_sha256_by_bucket": [
                            row["bucket_meta_key_sha256"]
                            for row in state["bucket_update_counts"]
                        ],
                        "bucket_meta_nbytes_sum_by_bucket": [
                            int(row["bucket_meta_nbytes_sum"])
                            for row in state["bucket_update_counts"]
                        ],
                        "is_last_by_bucket": [
                            bool(row["is_last"])
                            for row in state["bucket_update_counts"]
                        ],
                    },
                    "version_changes_used_for_gate": False,
                }
                delattr(self, _WEIGHT_SYNC_ATTR)
            else:
                payload = None
        if payload is not None:
            _record(payload)
        return updated

    setattr(observed, _OBSERVED_MARKER, True)
    updater_class.update_weights_from_shm = observed


def _delegate_spec(fullname: str, path: Any, target: Any, observer: "_DelegatingObserverFinder"):
    """Ask existing finders in their original order, then wrap their loader.

    Calling PathFinder directly here would skip Lumen-RL's installed
    _AtomPatchFinder.  This explicit delegation preserves every pre-existing
    finder, including custom ATOM and RL compatibility import hooks.
    """
    for finder in tuple(sys.meta_path):
        if finder is observer:
            continue
        find_spec = getattr(finder, "find_spec", None)
        if not callable(find_spec):
            continue
        spec = find_spec(fullname, path, target)
        if spec is None:
            continue
        if spec.loader is None:
            return spec
        loader = spec.loader

        class _ObserverLoader:
            def create_module(self, module_spec):
                create = getattr(loader, "create_module", None)
                return create(module_spec) if callable(create) else None

            def exec_module(self, module):
                loader.exec_module(module)
                if fullname == "atom.utils.region_graph":
                    _wrap_region_graph(module)
                elif fullname == "atom.model_engine.model_runner":
                    _wrap_model_runner(module)
                elif fullname == "atom.rollout.weight_updater":
                    _wrap_weight_updater(module)

            def __getattr__(self, name):
                return getattr(loader, name)

        spec.loader = _ObserverLoader()
        return spec
    return None


class _DelegatingObserverFinder:
    """Observe three pinned modules without bypassing existing finders."""

    _native_precision_pair_delegating_observer_v1 = True

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname not in {
            "atom.utils.region_graph",
            "atom.model_engine.model_runner",
            "atom.rollout.weight_updater",
        }:
            return None
        return _delegate_spec(fullname, path, target, self)


def _validate_arm_environment() -> dict[str, str]:
    arm = os.environ.get(ARM_ENV, "")
    precision = os.environ.get(PRECISION_ENV, "")
    expected = {"A1": "bf16", "A2": "bf16", "B1": "mxfp4", "B2": "mxfp4"}.get(arm)
    if expected is None or precision != expected:
        raise RuntimeError(f"precision-pair arm/precision mismatch: {arm!r}/{precision!r}")
    expected_flags = {
        "LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM": "0",
        "LUMEN_ATOM_NATIVE_MXFP4_GRAPH": "1" if precision == "mxfp4" else "0",
        "LUMEN_ATOM_MXFP4_2D": "1" if precision == "mxfp4" else "0",
        "ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM": "1" if precision == "mxfp4" else "0",
        "LUMEN_FAST_QUANT_DISPATCH": "1" if precision == "mxfp4" else "0",
        "RL2_BF16_GLUON_PREDICATE": "1" if precision == "bf16" else "0",
        "LUMEN_ATOM_CLEAN_MAIN_RECIPE": "0",
        "ATOM_FORCE_ATTN_TRITON": "0",
        "ATOM_ALIGNED_KV_PACK": "0",
        "LUMEN_ATOM_ALIGNED_GRAPH": "0",
        "LUMEN_ATOM_MAIN_AITER_COMPAT": "0",
        "LUMENRL_ATOM_OP_ALIGNMENT": "0",
    }
    mismatches = {
        name: {"expected": value, "actual": os.environ.get(name)}
        for name, value in expected_flags.items()
        if os.environ.get(name) != value
    }
    if mismatches:
        raise RuntimeError(f"precision-pair runtime route flags do not match the arm: {mismatches}")
    return {"arm": arm, "precision": precision, **expected_flags}


def install() -> None:
    """Install the read-only observer in each controller/EngineCore process."""
    global _FINDER
    root_value = os.environ.get(ROOT_ENV)
    if not root_value:
        raise RuntimeError(f"{ROOT_ENV} is required to install the precision-pair observer")
    root = Path(root_value).resolve(strict=True)
    if root != Path(__file__).resolve().parent:
        raise RuntimeError("precision-pair observer was imported from an unexpected root")
    phase_value = os.environ.get(PHASE_ENV)
    if not phase_value:
        raise RuntimeError(f"{PHASE_ENV} is required to collect graph phase receipts")
    Path(phase_value).parent.mkdir(parents=True, exist_ok=True)
    if not os.environ.get(CALLER_ROOT_ENV):
        raise RuntimeError(f"{CALLER_ROOT_ENV} is required for the trusted inventory")
    if not os.environ.get(MODEL_GATE_ROOT_ENV):
        raise RuntimeError(f"{MODEL_GATE_ROOT_ENV} is required for runtime source pins")
    _load_source_pins()
    route = _validate_arm_environment()
    pid = os.getpid()

    with _INSTALL_LOCK:
        if _FINDER is None or _FINDER not in sys.meta_path:
            existing = next(
                (
                    finder
                    for finder in sys.meta_path
                    if getattr(finder, "_native_precision_pair_delegating_observer_v1", False)
                ),
                None,
            )
            _FINDER = existing or _DelegatingObserverFinder()
            # The finder explicitly delegates to the current chain; putting it
            # first lets it wrap Lumen's spec without replacing that finder.
            sys.meta_path.insert(0, _FINDER)

        # Handle imports completed before observer installation (for example,
        # when a runtime module preloads ATOM before creating EngineCore).
        if "atom.utils.region_graph" in sys.modules:
            _wrap_region_graph(sys.modules["atom.utils.region_graph"])
        if "atom.model_engine.model_runner" in sys.modules:
            _wrap_model_runner(sys.modules["atom.model_engine.model_runner"])
        if "atom.rollout.weight_updater" in sys.modules:
            _wrap_weight_updater(sys.modules["atom.rollout.weight_updater"])

        if pid not in _INSTALL_PIDS:
            _INSTALL_PIDS.add(pid)
            _record(
                {
                    "event": "precision_pair_observer_installed",
                    "pid": pid,
                    "route": route,
                    "delegate_finder_count": len(sys.meta_path) - 1,
                    "candidate_startup_loaded": False,
                    "model_gate_startup_loaded": False,
                    "lumen_atom_patch_finder_preserved": True,
                    "graph_types_observed": ["TokenGraph", "ReqGraph"],
                }
            )
