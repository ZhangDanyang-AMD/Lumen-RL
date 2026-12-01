"""Worker-local source, ModelRunner, storage, and ReqGraph receipts.

This is a diagnostic observer. It imports no ATOM/AITER source from this
package and leaves the frozen caller files untouched.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import json
import math
import os
import sys
import threading
from importlib.machinery import PathFinder
from pathlib import Path
from typing import Any

from gate_contract import EXPECTED_MODEL_RUNNER


GATE_ENV = "NATIVE_MXFP4_MODEL_GATE_ROOT"
CANDIDATE_ENV = "NATIVE_MXFP4_CALLER_ROOT"
EVENTS_ENV = "NATIVE_MXFP4_MODEL_GATE_EVENTS"
PHASE_ENV = "NATIVE_MXFP4_MODEL_GATE_PHASE_FILE"
_INSTALLED = False


def _roots() -> tuple[Path, Path, dict[str, Any]]:
    gate_root = Path(os.environ[GATE_ENV]).resolve(strict=True)
    candidate_root = Path(os.environ[CANDIDATE_ENV]).resolve(strict=True)
    document = json.loads((gate_root / "gate_manifest.json").read_text(encoding="utf-8"))
    return gate_root, candidate_root, document


def _sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _module_hash(module_name: str) -> str:
    module = importlib.import_module(module_name)
    source = getattr(module, "__file__", None)
    if not source or not Path(source).is_file():
        raise RuntimeError(f"model-gate cannot locate imported source: {module_name}")
    return _sha256(Path(source).resolve())


def _record(payload: dict[str, Any]) -> None:
    path_text = os.environ.get(EVENTS_ENV)
    if not path_text:
        raise RuntimeError(f"{EVENTS_ENV} is required in the EngineCore worker")
    path = Path(path_text)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        # One append syscall keeps the bounded JSONL event atomic on the shared
        # run volume without importing a platform-specific locking module.
        if os.write(descriptor, line) != len(line):
            raise RuntimeError("short write while recording model-gate event")
    finally:
        os.close(descriptor)


def _phase() -> str:
    marker = os.environ.get(PHASE_ENV)
    if not marker:
        return "unmarked"
    try:
        return Path(marker).read_text(encoding="utf-8").strip() or "unmarked"
    except FileNotFoundError:
        return "unmarked"


def _key_value(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        return [_key_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _wrap_reqgraph(module: Any, expected_hash: str) -> None:
    source = Path(module.__file__).resolve()
    actual_hash = _sha256(source)
    if actual_hash != expected_hash:
        raise RuntimeError(f"region_graph.py hash mismatch: {actual_hash} != {expected_hash}")
    cls = module.TokenGraph
    if getattr(cls.record, "_native_model_gate_observer_v1", False):
        return
    original_record = cls.record
    original_replay = cls.replay

    def emit(kind: str, graph: Any, key: Any, phase: Any) -> None:
        if type(graph).__name__ != "ReqGraph" or _key_value(key) != [1, 0]:
            return
        entry = graph._buckets.get((phase, key))
        if entry is None:
            raise RuntimeError("ReqGraph call returned without its recorded B1 bucket")
        segments = int(entry[0].num_segments)
        if segments <= 0:
            raise RuntimeError("ReqGraph B1 receipt has no completed graph segments")
        _record({
            "event": kind,
            "graph_type": type(graph).__name__,
            "key": [1, 0],
            "graph_phase": None if phase is None else str(phase),
            "phase": _phase(),
            "segments": segments,
            "region_graph_sha256": actual_hash,
            "pid": os.getpid(),
        })

    @functools.wraps(original_record)
    def record(self: Any, forward: Any, args=(), kwargs=None, key=None, phase=None):
        actual_key = self.key(args, kwargs or {}) if key is None else key
        result = original_record(self, forward, args=args, kwargs=kwargs, key=key, phase=phase)
        emit("capture", self, actual_key, phase)
        return result

    @functools.wraps(original_replay)
    def replay(self: Any, args=(), kwargs=None, key=None, phase=None):
        actual_key = self.key(args, kwargs or {}) if key is None else key
        result = original_replay(self, args=args, kwargs=kwargs, key=key, phase=phase)
        emit("replay", self, actual_key, phase)
        return result

    record._native_model_gate_observer_v1 = True
    replay._native_model_gate_observer_v1 = True
    cls.record = record
    cls.replay = replay
    _record({
        "event": "reqgraph_observer_installed",
        "region_graph_sha256": actual_hash,
        "pid": os.getpid(),
    })


class _RegionGraphFinder:
    def find_spec(self, fullname: str, path=None, target=None):
        if fullname != "atom.utils.region_graph":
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
                _, _, manifest = _roots()
                _wrap_reqgraph(module, manifest["source_sha256"]["region_graph"])

            def __getattr__(self, name):
                return getattr(loader, name)

        spec.loader = _Loader()
        return spec


def _storage_receipt(worker: Any) -> dict[str, dict[str, int]]:
    model = getattr(worker, "model", None)
    named_modules = getattr(model, "named_modules", None)
    if not callable(named_modules):
        raise RuntimeError("real ModelRunner did not expose its loaded module tree")
    result: dict[str, dict[str, int]] = {}
    for _path, layer in named_modules():
        if getattr(layer, "mxfp4_2d", False) is not True:
            continue
        name = str(getattr(layer, "prefix", ""))
        if name.endswith(".self_attn.qkv_proj"):
            projection = "qkv_proj"
        elif name.endswith(".self_attn.o_proj"):
            projection = "o_proj"
        else:
            continue
        caller = getattr(layer, "_native_mxfp4_caller", None)
        bindings = getattr(caller, "_bindings", {}) if caller is not None else {}
        binding = bindings.get(name)
        if binding is None or binding.projection != projection:
            raise RuntimeError(f"worker has no candidate binding for {name}")
        result[name] = {
            "weight": int(layer.weight.data_ptr()),
            "scale": int(layer.weight_scale.data_ptr()),
            "prepared_weight": int(binding.prepared_weight.data_ptr()),
            "prepared_scale": int(binding.prepared_scale.data_ptr()),
        }
    if len(result) != 72:
        raise RuntimeError(f"real worker storage receipt has {len(result)} QKV/O layers, expected 72")
    return result


def _compare_asm_plain_outputs(torch: Any, asm_output: Any, plain_output: Any) -> dict[str, Any]:
    """Compare real outputs without retaining tensors in the worker receipt."""
    if not torch.is_tensor(asm_output) or not torch.is_tensor(plain_output):
        raise RuntimeError("ASM/plain public GEMM comparison did not return tensors")
    if (
        tuple(asm_output.shape) != tuple(plain_output.shape)
        or asm_output.dtype != plain_output.dtype
        or asm_output.device != plain_output.device
    ):
        raise RuntimeError("ASM/plain public GEMM output metadata differs")
    torch.cuda.synchronize()
    exact_equal = bool(torch.equal(asm_output, plain_output))
    finite = bool(torch.isfinite(asm_output).all().item()) and bool(
        torch.isfinite(plain_output).all().item()
    )
    max_abs_diff = None
    sum_squared_diff = None
    if finite:
        difference = asm_output.to(dtype=torch.float32) - plain_output.to(dtype=torch.float32)
        max_abs_diff = float(difference.abs().max().item())
        sum_squared_diff = float(difference.to(dtype=torch.float64).square().sum().item())
    torch.cuda.synchronize()
    return {
        "exact_equal": exact_equal,
        "finite": finite,
        "max_abs_diff": max_abs_diff,
        "sum_squared_diff": sum_squared_diff,
        "output_elements": int(asm_output.numel()),
    }


def _install_asm_plain_compare(caller: Any) -> None:
    """Re-run the public plain GEMM beside actual M=32768 ASM worker calls."""
    if getattr(caller, "_native_model_gate_asm_plain_compare_v1", False):
        return
    torch = getattr(caller, "torch", None)
    original = getattr(caller, "dispatch", None)
    if torch is None or not callable(original):
        raise RuntimeError("native caller lacks its tensor runtime or dispatch method")
    state: dict[str, Any] = {
        "lock": threading.RLock(),
        "unexpected_asm_dispatch_calls": 0,
        "projections": {
            projection: {
                "asm_dispatch_calls": 0,
                "layers": set(),
                "duplicate_layer_calls": 0,
                "plain_calls": 0,
                "compared_calls": 0,
                "exact_equal_calls": 0,
                "finite_calls": 0,
                "unexpected_shape_calls": 0,
                "wrong_generation_calls": 0,
                "max_abs_diff": 0.0,
                "sum_squared_diff": 0.0,
                "output_elements": 0,
            }
            for projection in ("qkv_proj", "o_proj")
        },
    }

    @functools.wraps(original)
    def compare_dispatch(*args: Any, **kwargs: Any) -> Any:
        phase = _phase()
        asm_output = original(*args, **kwargs)
        if phase != "m32768_prefill":
            return asm_output
        name = str(kwargs.get("name", ""))
        if name.endswith(".self_attn.qkv_proj"):
            projection, n = "qkv_proj", 6144
        elif name.endswith(".self_attn.o_proj"):
            projection, n = "o_proj", 4096
        else:
            with state["lock"]:
                state["unexpected_asm_dispatch_calls"] += 1
            return asm_output
        record = caller.snapshot().get("last_dispatch_by_registered_layer", {}).get(name, {})
        if record.get("strategy") != "asm":
            return asm_output
        with state["lock"]:
            projection_state = state["projections"][projection]
            projection_state["asm_dispatch_calls"] += 1
            if name in projection_state["layers"]:
                projection_state["duplicate_layer_calls"] += 1
            else:
                projection_state["layers"].add(name)
            if record.get("shape") != [32768, n, 4096]:
                projection_state["unexpected_shape_calls"] += 1
                return asm_output
            if record.get("generation") != 1:
                projection_state["wrong_generation_calls"] += 1
                return asm_output
        plain_call = kwargs.get("plain_call")
        if not callable(plain_call):
            raise RuntimeError("ASM dispatch did not preserve the public plain fallback callable")
        plain_output = plain_call()
        with state["lock"]:
            projection_state["plain_calls"] += 1
        comparison = _compare_asm_plain_outputs(torch, asm_output, plain_output)
        if comparison["output_elements"] != 32768 * n:
            raise RuntimeError("ASM/plain public GEMM output has an unexpected element count")
        with state["lock"]:
            projection_state["compared_calls"] += 1
            projection_state["output_elements"] += comparison["output_elements"]
            if comparison["exact_equal"]:
                projection_state["exact_equal_calls"] += 1
            if comparison["finite"]:
                projection_state["finite_calls"] += 1
                projection_state["max_abs_diff"] = max(
                    projection_state["max_abs_diff"], comparison["max_abs_diff"]
                )
                projection_state["sum_squared_diff"] += comparison["sum_squared_diff"]
        return asm_output

    caller.dispatch = compare_dispatch
    caller._native_model_gate_asm_plain_compare_state_v1 = state
    caller._native_model_gate_asm_plain_compare_v1 = True


def _asm_plain_compare_receipt(caller: Any) -> dict[str, Any]:
    state = getattr(caller, "_native_model_gate_asm_plain_compare_state_v1", None)
    if not isinstance(state, dict):
        raise RuntimeError("real worker ASM/plain comparator was not installed")
    with state["lock"]:
        projections = {}
        for projection, source in state["projections"].items():
            count = source["compared_calls"]
            elements = source["output_elements"]
            projections[projection] = {
                "asm_dispatch_calls": source["asm_dispatch_calls"],
                "unique_layers": len(source["layers"]),
                "duplicate_layer_calls": source["duplicate_layer_calls"],
                "plain_calls": source["plain_calls"],
                "compared_calls": count,
                "exact_equal_calls": source["exact_equal_calls"],
                "finite_calls": source["finite_calls"],
                "unexpected_shape_calls": source["unexpected_shape_calls"],
                "wrong_generation_calls": source["wrong_generation_calls"],
                "max_abs_diff": source["max_abs_diff"] if source["finite_calls"] else None,
                "rms_abs_diff": (
                    math.sqrt(source["sum_squared_diff"] / elements)
                    if source["finite_calls"] and elements else None
                ),
                "output_elements": elements,
                "shape": [32768, 6144 if projection == "qkv_proj" else 4096, 4096],
                "layer_names": sorted(source["layers"]),
            }
        unexpected = state["unexpected_asm_dispatch_calls"]
    completed = all(row["compared_calls"] == 36 for row in projections.values()) and unexpected == 0
    return {
        "schema": "native-mxfp4-asm-plain-output-compare-v1",
        "phase": "m32768_prefill",
        "status": "complete" if completed else "incomplete",
        "unexpected_asm_dispatch_calls": unexpected,
        "projections": projections,
    }


def _install_storage_receipt(worker: Any) -> None:
    worker_class = type(worker)
    if getattr(worker_class, "_native_model_gate_storage_receipt_v1", False):
        return
    original = getattr(worker_class, "get_lumen_refit_receipt", None)
    if not callable(original):
        raise RuntimeError("real RLHFModelRunner lacks native refit receipt API")

    @functools.wraps(original)
    def with_storage(self: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        receipt = original(self, *args, **kwargs)
        augmented = dict(receipt)
        augmented["native_model_gate_storage"] = _storage_receipt(self)
        caller = getattr(self, "_native_mxfp4_caller_v1", None)
        if caller is not None:
            augmented["native_model_gate_asm_plain_compare"] = _asm_plain_compare_receipt(caller)
        return augmented

    with_storage._native_model_gate_storage_receipt_v1 = True
    worker_class.get_lumen_refit_receipt = with_storage
    worker_class._native_model_gate_storage_receipt_v1 = True


def _record_worker_startup(worker: Any, runner_module: Any) -> None:
    _, candidate_root, manifest = _roots()
    if not any(
        base.__name__ == "RLHFModelRunner"
        and base.__module__ == "atom.rollout.model_runner_ext"
        for base in type(worker).__mro__
    ):
        raise RuntimeError("loaded worker does not inherit the pinned RLHFModelRunner")
    expected = manifest["source_sha256"]
    module_names = {
        "model_runner": "atom.model_engine.model_runner",
        "rlhf_model_runner": "atom.rollout.model_runner_ext",
        "weight_updater": "atom.rollout.weight_updater",
        "native_quant_main": "lumenrl.engine.inference.atom_patch.quant_main",
        "native_refit_main": "lumenrl.engine.inference.atom_patch.refit_main",
        "native_preflight": "lumenrl.engine.inference.atom_patch.native_mxfp4_preflight",
        "region_graph": "atom.utils.region_graph",
        "aiter_gemm": "aiter.ops.gemm_op_a4w4",
        "aiter_config": "aiter.jit.core",
        "aiter_gemm_common": "aiter.ops.gemm_op_common",
        "aiter_weight_shuffle": "aiter.ops.shuffle",
        "aiter_scale_shuffle": "aiter.ops.triton.utils.shuffle",
    }
    source_hashes = {key: _module_hash(module_name) for key, module_name in module_names.items()}
    for key, expected_hash in expected.items():
        if key in source_hashes and source_hashes[key] != expected_hash:
            raise RuntimeError(f"worker runtime source hash mismatch for {key}: {source_hashes[key]} != {expected_hash}")
    config = getattr(worker, "config", None)
    model_path = Path(str(getattr(config, "model", ""))).expanduser()
    model_config = model_path / "config.json"
    model_config_hash = _sha256(model_config.resolve(strict=True))
    startup = getattr(worker, "_native_mxfp4_startup_receipt_v1", None)
    if not isinstance(startup, dict):
        raise RuntimeError("candidate loader did not install a worker startup receipt")
    caller = getattr(worker, "_native_mxfp4_caller_v1", None)
    if caller is None or caller.snapshot().get("registered_layers") != 72:
        raise RuntimeError("candidate caller registration is incomplete")
    _install_asm_plain_compare(caller)
    world_size = int(getattr(worker, "world_size", -1))
    rank = int(getattr(worker, "rank", -1))
    if rank != 0 or world_size != 1:
        raise RuntimeError("real-model gate requires rank 0/world size 1")
    if startup.get("inventory_target_count") != 144 or startup.get("model_config_sha256") != expected["model_config"]:
        raise RuntimeError("candidate startup receipt disagrees with pinned Base inventory")
    projection_counts = {"qkv_proj": 0, "o_proj": 0}
    for name in caller.snapshot().get("last_dispatch_by_registered_layer", {}):
        if name.endswith(".self_attn.qkv_proj"):
            projection_counts["qkv_proj"] += 1
        elif name.endswith(".self_attn.o_proj"):
            projection_counts["o_proj"] += 1
    # The initial caller snapshot contains no dispatch records. Derive the
    # registration split from the model layers and their installed bindings.
    if projection_counts != {"qkv_proj": 36, "o_proj": 36}:
        projection_counts = {"qkv_proj": 0, "o_proj": 0}
        for _path, layer in worker.model.named_modules():
            name = str(getattr(layer, "prefix", ""))
            if getattr(layer, "_native_mxfp4_caller", None) is not caller:
                continue
            if name.endswith(".self_attn.qkv_proj"):
                projection_counts["qkv_proj"] += 1
            elif name.endswith(".self_attn.o_proj"):
                projection_counts["o_proj"] += 1
    if projection_counts != {"qkv_proj": 36, "o_proj": 36}:
        raise RuntimeError(f"real worker projection registration mismatch: {projection_counts}")

    _install_storage_receipt(worker)
    from native_inventory import load_trusted_inventory
    from native_integration import _target_inventory

    inventory = load_trusted_inventory()
    actual_target_names = sorted(_target_inventory(worker))
    actual_selected_names = sorted(_storage_receipt(worker))
    if actual_target_names != sorted(inventory["target_names"]):
        raise RuntimeError("live worker refit target names differ from the pinned Base inventory")
    if actual_selected_names != sorted(inventory["selected_layer_names"]):
        raise RuntimeError("live worker selected QKV/O linears differ from the pinned inventory")
    _record({
        "event": "worker_startup",
        "worker_class": f"{type(worker).__module__}.{type(worker).__name__}",
        "rank": rank,
        "world_size": world_size,
        "pid": os.getpid(),
        "model_config_sha256": model_config_hash,
        "inventory_target_count": int(startup["inventory_target_count"]),
        "registered_qkv_o_count": int(startup["registered_qkv_o_count"]),
        "target_names": actual_target_names,
        "selected_layer_names": actual_selected_names,
        "projection_counts": projection_counts,
        "candidate_enabled": caller.snapshot().get("enabled") is True,
        "candidate_manifest_sha256": _sha256(candidate_root / "candidate_manifest.json"),
        "source_hashes": source_hashes,
    })


def _wrap_model_runner(module: Any) -> None:
    _, candidate_root, _manifest = _roots()
    candidate_path = str(candidate_root)
    if candidate_path not in sys.path:
        sys.path.insert(0, candidate_path)
    adapter = importlib.import_module("native_startup_adapter")
    adapter.wrap_model_runner_module(module)
    runner_class = module.ModelRunner
    original = runner_class._build_and_load_model
    if getattr(original, "_native_model_gate_startup_observer_v1", False):
        return

    @functools.wraps(original)
    def observed(self: Any, *args: Any, **kwargs: Any):
        result = original(self, *args, **kwargs)
        _record_worker_startup(self, module)
        return result

    observed._native_model_gate_startup_observer_v1 = True
    runner_class._build_and_load_model = observed


class _ModelRunnerFinder:
    def find_spec(self, fullname: str, path=None, target=None):
        if fullname != "atom.model_engine.model_runner":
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
                _wrap_model_runner(module)

            def __getattr__(self, name):
                return getattr(loader, name)

        spec.loader = _Loader()
        return spec


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    gate_root, candidate_root, manifest = _roots()
    if os.environ.get("LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM") != "1":
        raise RuntimeError("native caller candidate opt-in must be exactly 1")
    if os.environ.get("LUMEN_ATOM_NATIVE_MXFP4_GRAPH") != "1":
        raise RuntimeError("native MXFP4 startup integration must be enabled")
    for root in (str(gate_root), str(candidate_root)):
        if root not in sys.path:
            sys.path.insert(0, root)
    graph_module = "atom.utils.region_graph"
    if graph_module in sys.modules:
        module = sys.modules[graph_module]
        _wrap_reqgraph(module, manifest["source_sha256"]["region_graph"])
    elif not any(isinstance(finder, _RegionGraphFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _RegionGraphFinder())

    runner_module = "atom.model_engine.model_runner"
    if runner_module in sys.modules:
        _wrap_model_runner(sys.modules[runner_module])
    elif not any(isinstance(finder, _ModelRunnerFinder) for finder in sys.meta_path):
        # The frozen candidate finder returns a spec and prevents later finders
        # from running. Take ownership before it, load via PathFinder, then
        # explicitly chain its public adapter before this observer wrapper.
        sys.meta_path.insert(0, _ModelRunnerFinder())
    _INSTALLED = True
    _record({"event": "model_gate_observer_installed", "pid": os.getpid()})
