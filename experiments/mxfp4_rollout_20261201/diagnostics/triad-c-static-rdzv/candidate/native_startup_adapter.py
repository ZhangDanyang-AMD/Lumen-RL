"""Default-off worker startup hook for the pinned native Qwen3-8B runner."""

from __future__ import annotations

import functools
import hashlib
import importlib
import inspect
import json
import os
import sys
from importlib.machinery import PathFinder
from pathlib import Path
from typing import Any, Callable

from native_caller import CallerUnavailable
from native_integration import install_native_mxfp4_worker
from native_inventory import (
    BASE_CONFIG_FIELDS,
    MODEL_ID,
    SOURCE_PINS,
    load_trusted_inventory,
)


ENABLE_ENV = "LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM"
RUNNER_MODULE = "atom.model_engine.model_runner"
RUNNER_SOURCE_SHA256 = SOURCE_PINS["model_runner"]["sha256"]


def _sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _selected_layers(worker: Any) -> list[tuple[str, str, Any]]:
    model = getattr(worker, "model", None)
    named_modules = getattr(model, "named_modules", None)
    if not callable(named_modules):
        raise CallerUnavailable("ModelRunner did not expose the loaded model module tree")
    selected = []
    for _path, layer in named_modules():
        if getattr(layer, "mxfp4_2d", False) is not True:
            continue
        name = str(getattr(layer, "prefix", ""))
        if name.endswith(".self_attn.qkv_proj"):
            selected.append((name, "qkv_proj", layer))
        elif name.endswith(".self_attn.o_proj"):
            selected.append((name, "o_proj", layer))
    return selected


def _config_value(config: Any, key: str) -> Any:
    if isinstance(config, dict):
        return config.get(key)
    return getattr(config, key, None)


def _validate_base_model_config(runner_config: Any) -> str:
    """Require the exact Base config bytes and its reviewed architecture."""
    model_path = Path(str(getattr(runner_config, "model", ""))).expanduser()
    config_path = model_path / "config.json"
    if not config_path.is_file():
        raise CallerUnavailable(
            "native caller requires a readable local Base model config.json"
        )
    expected_hash = SOURCE_PINS["hf_model_config"]["sha256"]
    actual_hash = _sha256(config_path.resolve())
    if actual_hash != expected_hash:
        raise CallerUnavailable(
            f"Base model config drift: {actual_hash} != {expected_hash}"
        )
    try:
        with config_path.open(encoding="utf-8") as config_file:
            raw_config = json.load(config_file)
    except (OSError, ValueError) as error:
        raise CallerUnavailable(f"cannot read Base model config.json: {error}") from error
    for key, expected in BASE_CONFIG_FIELDS.items():
        if raw_config.get(key) != expected:
            raise CallerUnavailable(f"Base model config field drift: {key}")

    hf_config = getattr(runner_config, "hf_config", None)
    if hf_config is None:
        raise CallerUnavailable("ModelRunner did not expose its loaded HF config")
    for key, expected in BASE_CONFIG_FIELDS.items():
        if _config_value(hf_config, key) != expected:
            raise CallerUnavailable(f"loaded HF config field drift: {key}")
    return actual_hash


def _after_native_model_load(worker: Any) -> None:
    config = getattr(worker, "config", None)
    if config is None:
        raise CallerUnavailable("ModelRunner worker did not expose its config")
    config_sha256 = _validate_base_model_config(config)
    if bool(getattr(config, "disagg_is_decode", False)):
        raise CallerUnavailable("native caller startup adapter excludes disaggregated decode")
    inventory = load_trusted_inventory()
    updater_module = importlib.import_module("atom.rollout.weight_updater")
    updater_class = getattr(updater_module, "WeightUpdaterMixin", None)
    if not isinstance(updater_class, type):
        raise CallerUnavailable("ATOM WeightUpdaterMixin is unavailable in ModelRunner worker")
    quant_main = importlib.import_module("lumenrl.engine.inference.atom_patch.quant_main")
    caller = install_native_mxfp4_worker(
        worker,
        updater_class,
        quant_main,
        _selected_layers(worker),
    )
    if caller is None:
        raise CallerUnavailable("native caller unexpectedly remained disabled after opt-in")
    # Keep only the bounded aggregate receipt on the worker; no tensor data or
    # model outputs enter logs or cross-process messages.
    worker._native_mxfp4_startup_receipt_v1 = {
        "model_id": inventory["model_id"],
        "model_config_sha256": config_sha256,
        "inventory_target_count": len(inventory["target_names"]),
        "registered_qkv_o_count": caller.snapshot()["registered_layers"],
        "caller": caller.snapshot(),
    }
    print(
        "NATIVE_MXFP4_CALLER_INSTALLED "
        f"pid={os.getpid()} rank={getattr(worker, 'rank', 'unknown')} "
        f"receipt={worker._native_mxfp4_startup_receipt_v1}",
        file=sys.stderr,
        flush=True,
    )


def wrap_model_runner_module(
    module: Any,
    *,
    after_load: Callable[[Any], None] = _after_native_model_load,
    expected_source_sha256: str = RUNNER_SOURCE_SHA256,
) -> bool:
    """Observe the base ModelRunner after successful model load, before use."""
    source_path = getattr(module, "__file__", None)
    if not source_path:
        raise CallerUnavailable("cannot locate imported ModelRunner source")
    actual_hash = _sha256(Path(source_path).resolve())
    if actual_hash != expected_source_sha256:
        raise CallerUnavailable(
            f"ModelRunner source drift: {actual_hash} != {expected_source_sha256}"
        )
    runner_class = getattr(module, "ModelRunner", None)
    if not isinstance(runner_class, type):
        raise CallerUnavailable("pinned ModelRunner module lacks its ModelRunner class")
    original = getattr(runner_class, "_build_and_load_model", None)
    if not callable(original):
        raise CallerUnavailable("pinned ModelRunner lacks _build_and_load_model")
    if getattr(original, "_native_mxfp4_startup_adapter_v1", False):
        return True
    signature = inspect.signature(original)
    if tuple(signature.parameters)[:2] != ("self", "model_class"):
        raise CallerUnavailable("ModelRunner model-load method signature changed")

    @functools.wraps(original)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(self, *args, **kwargs)
        if os.environ.get(ENABLE_ENV) == "1":
            after_load(self)
        return result

    wrapped._native_mxfp4_startup_adapter_v1 = True
    runner_class._build_and_load_model = wrapped
    return True


def install() -> bool:
    """Register a precise ModelRunner import hook only under exact opt-in."""
    if os.environ.get(ENABLE_ENV) != "1":
        return False
    load_trusted_inventory()

    class _ModelRunnerFinder:
        _native_mxfp4_model_runner_finder_v1 = True

        def find_spec(self, fullname: str, path: Any = None, target: Any = None):
            if fullname != RUNNER_MODULE:
                return None
            spec = PathFinder.find_spec(fullname, path)
            if spec is None or spec.loader is None:
                return spec
            loader = spec.loader

            class _ModelRunnerLoader:
                def create_module(self, module_spec: Any):
                    create = getattr(loader, "create_module", None)
                    return create(module_spec) if create is not None else None

                def exec_module(self, module: Any) -> None:
                    loader.exec_module(module)
                    wrap_model_runner_module(module)

                def __getattr__(self, name: str) -> Any:
                    return getattr(loader, name)

            spec.loader = _ModelRunnerLoader()
            return spec

    if RUNNER_MODULE in sys.modules:
        wrap_model_runner_module(sys.modules[RUNNER_MODULE])
    elif not any(
        getattr(finder, "_native_mxfp4_model_runner_finder_v1", False)
        for finder in sys.meta_path
    ):
        sys.meta_path.insert(0, _ModelRunnerFinder())
    return True

