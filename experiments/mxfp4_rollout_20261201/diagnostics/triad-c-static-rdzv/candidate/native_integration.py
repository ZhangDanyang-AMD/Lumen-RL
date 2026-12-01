"""Default-off binding from native quant_main and worker refit to the caller."""

from __future__ import annotations

import functools
import hashlib
import os
import contextvars
from collections.abc import Iterable, Set
from pathlib import Path
from typing import Any, Callable

from native_caller import (
    EXPECTED_QUANT_MAIN_SHA256,
    NativeMxfp4Caller,
    CallerUnavailable,
    install_worker_refit_hooks,
    native_complete_refit_receipt,
    native_expected_refit_target_count,
    native_next_refit_generation,
)
from native_inventory import load_trusted_inventory


ENABLE_ENV = "LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM"
CALLER_ATTR = "_native_mxfp4_caller"
PROJECTION_ATTR = "_native_mxfp4_projection"
WORKER_CALLER_ATTR = "_native_mxfp4_caller_v1"
EXPECTED_REFIT_TARGET_COUNT = 144
EXPECTED_SELECTED_LAYER_COUNT = 72
EXPECTED_LAYERS_PER_PROJECTION = 36
_ACTIVE_CALL = contextvars.ContextVar("native_mxfp4_active_gemm", default=None)
_DISABLED_CALLER = NativeMxfp4Caller()


def _sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _module_source_path(module: Any) -> str:
    source_path = getattr(module, "__file__", None)
    if not source_path:
        raise CallerUnavailable("cannot locate native quant_main source")
    return str(Path(source_path).resolve())


def install_native_quant_callsite(
    quant_main_module: Any, *, linear_module: Any | None = None
) -> bool:
    """Wrap native `_gemm_2d` and its public AITER GEMM call under opt-in.

    Native quantization and output allocation stay in `_gemm_2d`. The public
    GEMM adapter uses canonical parameter objects and calls the exact original
    AITER function for every fallback branch.
    """
    if os.environ.get(ENABLE_ENV) != "1":
        return False
    source_path = _module_source_path(quant_main_module)
    actual_hash = _sha256(source_path)
    if actual_hash != EXPECTED_QUANT_MAIN_SHA256:
        raise CallerUnavailable(
            f"native quant_main source drift: {actual_hash} != {EXPECTED_QUANT_MAIN_SHA256}"
        )
    original = getattr(quant_main_module, "_gemm_2d", None)
    if not callable(original):
        raise CallerUnavailable("native quant_main lacks the _gemm_2d linear callsite")
    if getattr(original, "_native_mxfp4_context_v1", False):
        return True
    if linear_module is None:
        import importlib

        linear_module = importlib.import_module("atom.model_ops.linear")
    original_public_gemm = getattr(linear_module, "gemm_afp4wfp4", None)
    if not callable(original_public_gemm):
        raise CallerUnavailable("native linear module lacks public gemm_afp4wfp4")

    if not getattr(original_public_gemm, "_native_mxfp4_dispatch_v1", False):
        @functools.wraps(original_public_gemm)
        def routed_public_gemm(*args: Any, **kwargs: Any) -> Any:
            active = _ACTIVE_CALL.get()
            if active is None or len(args) < 6:
                return original_public_gemm(*args, **kwargs)
            caller, layer, projection = active
            activation, _packed_weight, activation_scale = args[:3]
            output_dtype = args[4]
            packed_weight, packed_scale = args[1], args[3]
            if (
                int(packed_weight.data_ptr()) != int(layer.weight.data_ptr())
                or int(packed_scale.data_ptr()) != int(layer.weight_scale.data_ptr())
            ):
                return original_public_gemm(*args, **kwargs)

            def plain_call() -> Any:
                return original_public_gemm(*args, **kwargs)

            return caller.dispatch(
                name=str(layer.prefix),
                projection=projection,
                activation_fp4=activation,
                activation_scale=activation_scale,
                weight=layer.weight,
                weight_scale=layer.weight_scale,
                generation=caller.generation,
                output_dtype=output_dtype,
                plain_call=plain_call,
            )

        routed_public_gemm._native_mxfp4_dispatch_v1 = True
        linear_module.gemm_afp4wfp4 = routed_public_gemm

    @functools.wraps(original)
    def routed_context(linear: Any, layer: Any, x: Any, x_scale: Any, otype: Any) -> Any:
        caller = getattr(layer, CALLER_ATTR, None)
        projection = getattr(layer, PROJECTION_ATTR, None)
        if caller is None or not caller.enabled or projection not in ("qkv_proj", "o_proj"):
            return original(linear, layer, x, x_scale, otype)
        token = _ACTIVE_CALL.set((caller, layer, projection))
        try:
            return original(linear, layer, x, x_scale, otype)
        finally:
            _ACTIVE_CALL.reset(token)

    routed_context._native_mxfp4_context_v1 = True
    quant_main_module._gemm_2d = routed_context
    return True


def _target_inventory(worker: Any) -> set[str]:
    mapping_method = getattr(worker, "_get_param_to_module_mapping", None)
    if not callable(mapping_method):
        raise CallerUnavailable("worker lacks its native parameter-to-module inventory")
    mapping = mapping_method()
    return {
        str(name)
        for name, (module, param_name, _param) in mapping.items()
        if getattr(module, "mxfp4_2d", False) is True and param_name == "weight"
    }


def install_worker_dispatch_receipt(
    updater_class: type,
    caller_getter: Callable[[Any], NativeMxfp4Caller],
) -> bool:
    """Expose bounded caller counters through the native worker receipt API."""
    original = getattr(updater_class, "get_lumen_refit_receipt", None)
    if not callable(original):
        raise CallerUnavailable("worker lacks its native refit receipt API")
    if getattr(original, "_native_mxfp4_dispatch_receipt_v1", False):
        return True

    @functools.wraps(original)
    def with_dispatch(self: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        receipt = original(self, *args, **kwargs)
        caller = caller_getter(self)
        if caller is None or not caller.enabled:
            return receipt
        result = dict(receipt)
        result["native_mxfp4_caller"] = caller.snapshot()
        return result

    with_dispatch._native_mxfp4_dispatch_receipt_v1 = True
    setattr(updater_class, "get_lumen_refit_receipt", with_dispatch)
    return True


def install_native_mxfp4_worker(
    worker: Any,
    updater_class: type,
    quant_main_module: Any,
    selected_layers: Iterable[tuple[str, str, Any]],
    *,
    caller_factory: Callable[..., NativeMxfp4Caller] = NativeMxfp4Caller.from_environment,
) -> NativeMxfp4Caller | None:
    """Install a worker-local caller after matching trusted model inventories.

    The expected names are generated from the pinned 36-layer Qwen3-8B
    architecture and native quant/refit rules. The full refit target inventory
    and all 72 selected QKV/O linears are compared before wrapping either seam.
    """
    if os.environ.get(ENABLE_ENV) != "1":
        return None
    inventory = load_trusted_inventory()
    expected_target_names = set(inventory["target_names"])
    expected_selected_layer_names = set(inventory["selected_layer_names"])
    if not isinstance(worker, updater_class):
        raise CallerUnavailable("installation must run on the native ModelRunner updater worker")
    if len(expected_target_names) != EXPECTED_REFIT_TARGET_COUNT:
        raise CallerUnavailable("generated refit inventory must contain exactly 144 targets")
    if len(expected_selected_layer_names) != EXPECTED_SELECTED_LAYER_COUNT:
        raise CallerUnavailable("generated QKV/O inventory must contain exactly 72 linears")

    actual_targets = _target_inventory(worker)
    if actual_targets != set(expected_target_names):
        missing = sorted(set(expected_target_names) - actual_targets)[:3]
        extra = sorted(actual_targets - set(expected_target_names))[:3]
        raise CallerUnavailable(
            f"native refit target inventory drift: missing={missing}, extra={extra}"
        )
    if int(getattr(worker, "world_size", -1)) != 1:
        raise CallerUnavailable("native A4W4 caller candidate requires TP1 worker")
    if native_expected_refit_target_count(
        worker, expected_count=EXPECTED_REFIT_TARGET_COUNT
    ) != EXPECTED_REFIT_TARGET_COUNT:
        raise CallerUnavailable("native refit receipt disagrees with trusted target count")

    selected = list(selected_layers)
    selected_by_name = {str(name): (str(projection), layer) for name, projection, layer in selected}
    if len(selected_by_name) != len(selected):
        raise CallerUnavailable("duplicate QKV/O layer in selected-layer inventory")
    if set(selected_by_name) != set(expected_selected_layer_names):
        raise CallerUnavailable("selected QKV/O linears differ from trusted model inventory")
    projection_counts = {"qkv_proj": 0, "o_proj": 0}
    target_modules = {
        id(module)
        for _name, (module, param_name, _param) in worker._get_param_to_module_mapping().items()
        if getattr(module, "mxfp4_2d", False) is True and param_name == "weight"
    }
    for name, (projection, layer) in selected_by_name.items():
        if projection not in projection_counts or str(getattr(layer, "prefix", "")) != name:
            raise CallerUnavailable(f"invalid selected QKV/O binding: {name}")
        if id(layer) not in target_modules:
            raise CallerUnavailable(f"selected linear is absent from refit targets: {name}")
        projection_counts[projection] += 1
    if projection_counts != {"qkv_proj": 36, "o_proj": 36}:
        raise CallerUnavailable(f"QKV/O inventory split drift: {projection_counts}")

    if not install_native_quant_callsite(quant_main_module):
        return None
    generation = native_next_refit_generation(worker) - 1
    caller = caller_factory(initial_generation=generation)
    if not caller.enabled:
        raise CallerUnavailable("native caller factory returned a disabled caller under opt-in")
    for name, (projection, layer) in selected_by_name.items():
        if not caller.register_layer(name, projection, layer):
            raise CallerUnavailable(f"public AITER config rejected registered layer: {name}")
    if caller.snapshot()["registered_layers"] != EXPECTED_SELECTED_LAYER_COUNT:
        raise CallerUnavailable("native caller did not register all 72 selected linears")

    installed = install_worker_refit_hooks(
        updater_class,
        caller_getter=lambda instance: getattr(
            instance, WORKER_CALLER_ATTR, _DISABLED_CALLER
        ),
        generation_getter=native_next_refit_generation,
        receipt_getter=native_complete_refit_receipt,
        expected_target_count_getter=lambda _instance: EXPECTED_REFIT_TARGET_COUNT,
        weight_quantizer=quant_main_module.quantize_mxfp4_2d_weight,
        enabled=True,
    )
    if not installed:
        raise CallerUnavailable("worker refit receipt hooks were not installed")
    if not install_worker_dispatch_receipt(
        updater_class,
        caller_getter=lambda instance: getattr(
            instance, WORKER_CALLER_ATTR, _DISABLED_CALLER
        ),
    ):
        raise CallerUnavailable("worker caller dispatch receipt was not installed")
    setattr(worker, WORKER_CALLER_ATTR, caller)
    try:
        for name, (projection, layer) in selected_by_name.items():
            setattr(layer, CALLER_ATTR, caller)
            setattr(layer, PROJECTION_ATTR, projection)
    except Exception:
        for _name, (_projection, layer) in selected_by_name.items():
            layer.__dict__.pop(CALLER_ATTR, None)
            layer.__dict__.pop(PROJECTION_ATTR, None)
        worker.__dict__.pop(WORKER_CALLER_ATTR, None)
        raise
    return caller

