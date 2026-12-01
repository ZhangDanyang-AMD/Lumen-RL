"""Low-overhead worker receipts for the native-caller fixed prefill screen.

This observer never computes a second GEMM. CUDA events bracket the existing
native ``quant_main._gemm_2d`` call only; they do not claim to measure the
whole worker/model execution or end-to-end request.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import json
import os
import sys
import threading
from importlib.machinery import PathFinder
from pathlib import Path
from typing import Any


GATE_ENV = "NATIVE_MXFP4_MODEL_GATE_ROOT"
CANDIDATE_ENV = "NATIVE_MXFP4_CALLER_ROOT"
BENCH_ENV = "NATIVE_MXFP4_FIXED_WORKLOAD_ROOT"
EVENTS_ENV = "NATIVE_MXFP4_MODEL_GATE_EVENTS"
PHASE_ENV = "NATIVE_MXFP4_MODEL_GATE_PHASE_FILE"
ARM_ENV = "NATIVE_MXFP4_FIXED_WORKLOAD_ARM"
ENABLE_ENV = "LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM"
_MEASURED_PHASES = {"prefill_warmup": 0, "prefill_timed_0": 1, "prefill_timed_1": 2, "prefill_timed_2": 3}
_SELECTED_LAYER_CALLS_PER_FORWARD = 72
_WORKER_ATTR = "_native_caller_fixed_workload_recorder_v1"
_INSTALLED = False


def _sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _record_event(payload: dict[str, Any]) -> None:
    path_text = os.environ.get(EVENTS_ENV)
    if not path_text:
        raise RuntimeError(f"{EVENTS_ENV} must be set in the benchmark worker")
    path = Path(path_text)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        if os.write(descriptor, raw) != len(raw):
            raise RuntimeError("short write while recording benchmark worker event")
    finally:
        os.close(descriptor)


def _selected_layer(layer: Any) -> tuple[str, int, int] | None:
    if getattr(layer, "mxfp4_2d", False) is not True:
        return None
    name = str(getattr(layer, "prefix", ""))
    if name.endswith(".self_attn.qkv_proj"):
        return name, int(getattr(layer, "output_size", 6144)), 4096
    if name.endswith(".self_attn.o_proj"):
        return name, int(getattr(layer, "output_size", 4096)), 4096
    return None


class WorkerDispatchRecorder:
    """Measure actual selected native calls and retain bounded worker evidence."""

    def __init__(
        self,
        torch_module: Any,
        worker: Any,
        *,
        expected_quant_main_sha256: str | None = None,
        phase_file: Path | None = None,
    ) -> None:
        self.torch = torch_module
        self.worker = worker
        self.expected_quant_main_sha256 = expected_quant_main_sha256
        self._lock = threading.RLock()
        self._wrapped = False
        self._refit_generation: int | None = None
        self._call_counts: dict[tuple[str, int, int, int, int | None, str], int] = {}
        self._phase_file = phase_file or Path(os.environ[PHASE_ENV])
        self._forward_phase = "unmarked"
        self._forward_phase_calls_remaining = 0
        self._events: list[dict[str, Any]] = []

    def _phase_for_selected_call(self) -> str:
        # Each actual model forward visits the selected QKV/O inventory once.
        # Read the shared phase marker once per forward, not once per layer.
        if self._forward_phase_calls_remaining <= 0:
            try:
                self._forward_phase = self._phase_file.read_text(encoding="utf-8").strip() or "unmarked"
            except FileNotFoundError:
                self._forward_phase = "unmarked"
            self._forward_phase_calls_remaining = _SELECTED_LAYER_CALLS_PER_FORWARD
        self._forward_phase_calls_remaining -= 1
        return self._forward_phase

    def wrap_quant_main(self, quant_main_module: Any) -> None:
        if self._wrapped:
            return
        original = getattr(quant_main_module, "_gemm_2d", None)
        if not callable(original):
            raise RuntimeError("native quant_main has no callable _gemm_2d")
        module_path = getattr(quant_main_module, "__file__", None)
        if self.expected_quant_main_sha256 is not None:
            if not module_path:
                raise RuntimeError("cannot locate the loaded native quant_main source")
            actual = _sha256(Path(module_path).resolve())
            if actual != self.expected_quant_main_sha256:
                raise RuntimeError(
                    f"native quant_main source drift: {actual} != {self.expected_quant_main_sha256}"
                )

        @functools.wraps(original)
        def timed(linear: Any, layer: Any, x: Any, x_scale: Any, otype: Any):
            selected = _selected_layer(layer)
            if selected is None:
                return original(linear, layer, x, x_scale, otype)
            name, n, k = selected
            m = int(x.numel()) // int(x.shape[-1])
            component = "prefill" if m == 32768 else "decode_tail" if m == 2 else "other"
            with self._lock:
                phase = self._phase_for_selected_call()
                request_index = _MEASURED_PHASES.get(phase)
            start_event = end_event = None
            if (
                component in ("prefill", "decode_tail")
                and request_index is not None
                and not self.torch.cuda.is_current_stream_capturing()
            ):
                start_event = self.torch.cuda.Event(enable_timing=True)
                end_event = self.torch.cuda.Event(enable_timing=True)
                start_event.record()
            try:
                output = original(linear, layer, x, x_scale, otype)
            except BaseException:
                raise
            if start_event is not None and end_event is not None:
                end_event.record()

            caller = getattr(self.worker, "_native_mxfp4_caller_v1", None)
            caller_snapshot = caller.snapshot() if caller is not None else {}
            layer_dispatch = caller_snapshot.get("last_dispatch_by_registered_layer", {}).get(name, {})
            strategy = str(layer_dispatch.get("strategy", "plain"))
            generation_value = layer_dispatch.get("generation")
            if generation_value is None:
                generation_value = caller_snapshot.get("generation", self._refit_generation)
            generation = int(generation_value) if isinstance(generation_value, int) else None

            with self._lock:
                count_key = (name, m, n, k, generation, strategy)
                self._call_counts[count_key] = self._call_counts.get(count_key, 0) + 1
                if component in ("prefill", "decode_tail") and request_index is not None:
                    if start_event is not None and end_event is not None:
                        self._events.append({
                            "request_index": request_index,
                            "phase": phase,
                            "component": component,
                            "name": name,
                            "m": m,
                            "n": n,
                            "k": k,
                            "generation": generation,
                            "dispatch_strategy": strategy,
                            "kernel_name": layer_dispatch.get("kernel_name"),
                            "cuda_start_event": start_event,
                            "cuda_end_event": end_event,
                        })
            return output

        timed._native_caller_fixed_workload_timer_v1 = True
        quant_main_module._gemm_2d = timed
        self._wrapped = True

    def set_refit_generation(self, receipt: dict[str, Any]) -> None:
        value = receipt.get("refit_generation")
        if isinstance(value, int):
            self._refit_generation = value

    def snapshot(self) -> dict[str, Any]:
        if self._events:
            self.torch.cuda.synchronize()
        samples = []
        with self._lock:
            for row in self._events:
                item = {key: value for key, value in row.items() if not key.startswith("cuda_")}
                item["cuda_event_ms"] = float(row["cuda_start_event"].elapsed_time(row["cuda_end_event"]))
                samples.append(item)
            counts = [
                {
                    "name": key[0], "m": key[1], "n": key[2], "k": key[3],
                    "generation": key[4], "dispatch_strategy": key[5], "count": value,
                }
                for key, value in sorted(
                    self._call_counts.items(),
                    key=lambda item: (
                        item[0][0], item[0][1], item[0][2], item[0][3],
                        -1 if item[0][4] is None else item[0][4], item[0][5],
                    ),
                )
            ]
        return {
            "schema": "native-caller-fixed-workload-worker-receipt-v1",
            "selected_call_count": sum(row["count"] for row in counts),
            "shape_strategy_counts": counts,
            "samples": samples,
            "event_scope": "native_quant_main._gemm_2d; device elapsed only, includes activation quantization and selected GEMM call",
            "synchronization_count_during_snapshot": 1 if self._events else 0,
        }


def _roots() -> tuple[Path, Path, dict[str, Any]]:
    gate_root = Path(os.environ[GATE_ENV]).resolve(strict=True)
    candidate_root = Path(os.environ[CANDIDATE_ENV]).resolve(strict=True)
    manifest = json.loads((gate_root / "gate_manifest.json").read_text(encoding="utf-8"))
    return gate_root, candidate_root, manifest


def _target_inventory(worker: Any) -> tuple[list[str], list[str]]:
    mapping_method = getattr(worker, "_get_param_to_module_mapping", None)
    if not callable(mapping_method):
        raise RuntimeError("ModelRunner lacks its native parameter-to-module inventory")
    targets = []
    for name, (module, param_name, _param) in mapping_method().items():
        if getattr(module, "mxfp4_2d", False) is True and param_name == "weight":
            targets.append(str(name))
    selected = sorted(
        str(getattr(layer, "prefix", ""))
        for _path, layer in worker.model.named_modules()
        if _selected_layer(layer) is not None
    )
    return sorted(targets), selected


def _install_worker_measurement(worker: Any, runner_module: Any) -> None:
    _, candidate_root, manifest = _roots()
    if not any(
        base.__name__ == "RLHFModelRunner" and base.__module__ == "atom.rollout.model_runner_ext"
        for base in type(worker).__mro__
    ):
        raise RuntimeError("worker does not inherit the pinned RLHFModelRunner")
    if int(getattr(worker, "world_size", -1)) != 1 or int(getattr(worker, "rank", -1)) != 0:
        raise RuntimeError("fixed-workload benchmark requires TP1 rank 0")

    target_names, selected_names = _target_inventory(worker)
    candidate = os.environ.get(ENABLE_ENV) == "1"
    inventory = importlib.import_module("native_inventory").load_trusted_inventory()
    if target_names != sorted(inventory["target_names"]) or selected_names != sorted(inventory["selected_layer_names"]):
        raise RuntimeError("live Qwen3-8B MXFP4 inventory differs from the pinned 144/72 sets")
    config_path = Path(str(getattr(getattr(worker, "config", None), "model", ""))) / "config.json"
    model_config_hash = _sha256(config_path.resolve(strict=True))
    if model_config_hash != manifest["source_sha256"]["model_config"]:
        raise RuntimeError("worker loaded a different Base model config")
    caller = getattr(worker, "_native_mxfp4_caller_v1", None)
    if candidate and (caller is None or caller.snapshot().get("registered_layers") != 72):
        raise RuntimeError("candidate arm did not register all 72 QKV/O layers")
    if not candidate and caller is not None:
        raise RuntimeError("plain baseline unexpectedly installed the candidate caller")

    torch = importlib.import_module("torch")
    recorder = WorkerDispatchRecorder(
        torch,
        worker,
        expected_quant_main_sha256=manifest["source_sha256"]["native_quant_main"],
    )
    quant_main = importlib.import_module("lumenrl.engine.inference.atom_patch.quant_main")
    recorder.wrap_quant_main(quant_main)
    setattr(worker, _WORKER_ATTR, recorder)
    _install_refit_receipt_snapshot(worker)
    _record_event({
        "event": "fixed_workload_worker_startup",
        "schema": "native-caller-fixed-workload-worker-startup-v1",
        "pid": os.getpid(),
        "worker_class": f"{type(worker).__module__}.{type(worker).__name__}",
        "rank": 0,
        "world_size": 1,
        "candidate_enabled": candidate,
        "model_config_sha256": model_config_hash,
        "native_quant_main_sha256": _sha256(Path(quant_main.__file__).resolve()),
        "model_runner_sha256": _sha256(Path(runner_module.__file__).resolve()),
        "target_count": len(target_names),
        "selected_layer_count": len(selected_names),
        "selected_layer_names": selected_names,
        "candidate_startup_receipt": getattr(worker, "_native_mxfp4_startup_receipt_v1", None),
    })


def _install_refit_receipt_snapshot(worker: Any) -> None:
    updater_module = importlib.import_module("atom.rollout.weight_updater")
    updater_class = getattr(updater_module, "WeightUpdaterMixin", None)
    if not isinstance(updater_class, type):
        raise RuntimeError("ModelRunner worker lacks the native WeightUpdaterMixin")
    original = getattr(updater_class, "get_lumen_refit_receipt", None)
    if not callable(original):
        raise RuntimeError("native worker lacks get_lumen_refit_receipt")
    if getattr(original, "_native_caller_fixed_workload_receipt_v1", False):
        return

    @functools.wraps(original)
    def with_benchmark_receipt(self: Any, *args: Any, **kwargs: Any):
        receipt = original(self, *args, **kwargs)
        recorder = getattr(self, _WORKER_ATTR, None)
        result = dict(receipt)
        if recorder is not None:
            recorder.set_refit_generation(receipt)
            result["native_caller_fixed_workload"] = recorder.snapshot()
            caller = getattr(self, "_native_mxfp4_caller_v1", None)
            if caller is not None:
                result["native_mxfp4_caller"] = caller.snapshot()
        return result

    with_benchmark_receipt._native_caller_fixed_workload_receipt_v1 = True
    setattr(updater_class, "get_lumen_refit_receipt", with_benchmark_receipt)


def _wrap_model_runner(module: Any) -> None:
    gate_root, candidate_root, manifest = _roots()
    source = Path(module.__file__).resolve()
    actual = _sha256(source)
    if actual != manifest["source_sha256"]["model_runner"]:
        raise RuntimeError(f"ModelRunner source drift: {actual} != pinned source")
    runner_class = getattr(module, "ModelRunner", None)
    if not isinstance(runner_class, type):
        raise RuntimeError("pinned ModelRunner module lacks ModelRunner class")

    original = getattr(runner_class, "_build_and_load_model", None)
    if not callable(original):
        raise RuntimeError("pinned ModelRunner lacks _build_and_load_model")
    if getattr(original, "_native_caller_fixed_workload_v1", False):
        return

    candidate_enabled = os.environ.get(ENABLE_ENV) == "1"
    if candidate_enabled:
        candidate_path = str(candidate_root)
        if candidate_path not in sys.path:
            sys.path.insert(0, candidate_path)
        adapter = importlib.import_module("native_startup_adapter")
        adapter.wrap_model_runner_module(module)
        original = runner_class._build_and_load_model

    @functools.wraps(original)
    def observed(self: Any, *args: Any, **kwargs: Any):
        result = original(self, *args, **kwargs)
        _install_worker_measurement(self, module)
        return result

    observed._native_caller_fixed_workload_v1 = True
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
    gate_root, candidate_root, bench_root = (
        Path(os.environ[key]).resolve(strict=True) for key in (GATE_ENV, CANDIDATE_ENV, BENCH_ENV)
    )
    arm = os.environ.get(ARM_ENV)
    if arm not in ("A1", "B1", "B2", "A2"):
        raise RuntimeError(f"{ARM_ENV} must be one of A1/B1/B2/A2")
    candidate_enabled = arm.startswith("B")
    if (os.environ.get(ENABLE_ENV) == "1") != candidate_enabled:
        raise RuntimeError("native caller opt-in does not match the declared ABBA arm")
    for root in (str(bench_root), str(gate_root), str(candidate_root)):
        if root not in sys.path:
            sys.path.insert(0, root)

    from gate_contract import verify_candidate_manifest

    manifest = json.loads((gate_root / "gate_manifest.json").read_text(encoding="utf-8"))
    verify_candidate_manifest(candidate_root, manifest["candidate_manifest_sha256"])
    gate_observer = importlib.import_module("model_gate_observer")
    region_module = sys.modules.get("atom.utils.region_graph")
    if region_module is not None:
        gate_observer._wrap_reqgraph(region_module, manifest["source_sha256"]["region_graph"])
    elif not any(isinstance(finder, gate_observer._RegionGraphFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, gate_observer._RegionGraphFinder())

    runner_module = sys.modules.get("atom.model_engine.model_runner")
    if runner_module is not None:
        _wrap_model_runner(runner_module)
    elif not any(isinstance(finder, _ModelRunnerFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _ModelRunnerFinder())
    _INSTALLED = True
    _record_event({
        "event": "fixed_workload_observer_installed",
        "pid": os.getpid(),
        "arm": arm,
        "candidate_enabled": candidate_enabled,
    })
