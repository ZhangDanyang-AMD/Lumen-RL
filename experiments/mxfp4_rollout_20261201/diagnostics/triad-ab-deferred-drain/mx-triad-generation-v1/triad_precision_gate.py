"""Strict, cell-independent precision and public SHM receipt gates for triad."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def _canonical_sha256(value: Any) -> str:
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def expected_target_names() -> list[str]:
    suffixes = (
        ".self_attn.qkv_proj.weight",
        ".self_attn.o_proj.weight",
        ".mlp.gate_up_proj.weight",
        ".mlp.down_proj.weight",
    )
    return [f"model.layers.{layer}{suffix}" for layer in range(36) for suffix in suffixes]


def expected_selected_layer_names() -> list[str]:
    suffixes = (".self_attn.qkv_proj", ".self_attn.o_proj")
    return [f"model.layers.{layer}{suffix}" for layer in range(36) for suffix in suffixes]


EXPECTED_PACKED_SHAPES = {
    ".self_attn.qkv_proj.weight": ([6144, 2048], [6144, 128]),
    ".self_attn.o_proj.weight": ([4096, 2048], [4096, 128]),
    ".mlp.gate_up_proj.weight": ([24576, 2048], [24576, 128]),
    ".mlp.down_proj.weight": ([4096, 6144], [4096, 384]),
}


def validate_worker_inventory(
    inventory: Any, *, precision: str = "mxfp4", expected_arm: str | None = None
) -> None:
    if precision != "mxfp4":
        raise RuntimeError(f"triad precision gate only accepts mxfp4, got {precision!r}")
    if not isinstance(inventory, dict) or inventory.get("status") != "complete":
        raise RuntimeError("real worker precision inventory/storage receipt is missing")
    if inventory.get("precision") != precision:
        raise RuntimeError("worker inventory precision does not match the triad MXFP4 route")
    if expected_arm is not None and inventory.get("arm") != expected_arm:
        raise RuntimeError("worker inventory arm does not match the active triad arm")
    names = expected_target_names()
    if inventory.get("target_names") != names:
        raise RuntimeError("worker inventory does not match the trusted 144-module target-name set")
    if inventory.get("selected_layer_names") != expected_selected_layer_names():
        raise RuntimeError("worker inventory does not match the trusted 72 QKV/O layer-name set")
    rows = inventory.get("modules")
    if not isinstance(rows, list) or len(rows) != 144 or any(not isinstance(row, dict) for row in rows):
        raise RuntimeError("worker storage receipt does not describe all trusted targets")
    by_name = {row.get("name"): row for row in rows}
    if len(by_name) != 144 or set(by_name) != set(names):
        raise RuntimeError("worker storage receipt does not describe every trusted target exactly once")
    if inventory.get("precision_quantized_module_count") != 144:
        raise RuntimeError("MXFP4 worker inventory must confirm 144 quantized targets")

    head = inventory.get("lm_head")
    if not isinstance(head, dict) or head.get("mxfp4_2d") is not False:
        raise RuntimeError("lm_head must be explicitly confirmed as an unquantized module")
    if (
        "bfloat16" not in str(head.get("weight_dtype", "")).lower()
        or not isinstance(head.get("weight_storage_bytes"), int)
        or isinstance(head.get("weight_storage_bytes"), bool)
        or head["weight_storage_bytes"] <= 0
    ):
        raise RuntimeError("lm_head must have live BF16 weight storage")

    for name in names:
        row = by_name[name]
        suffix = next(s for s in EXPECTED_PACKED_SHAPES if name.endswith(s))
        expected_weight_shape, expected_scale_shape = EXPECTED_PACKED_SHAPES[suffix]
        if (
            row.get("mxfp4_2d") is not True
            or row.get("weight_packed") is not True
            or "float4_e2m1fn_x2" not in str(row.get("weight_dtype", "")).lower()
            or row.get("weight_shape") != expected_weight_shape
            or row.get("scale_present") is not True
            or row.get("scale_shape") != expected_scale_shape
            or not isinstance(row.get("weight_storage_bytes"), int)
            or isinstance(row.get("weight_storage_bytes"), bool)
            or row["weight_storage_bytes"] <= 0
            or not isinstance(row.get("scale_storage_bytes"), int)
            or isinstance(row.get("scale_storage_bytes"), bool)
            or row["scale_storage_bytes"] <= 0
        ):
            raise RuntimeError(f"MXFP4 target has an unexpected packed weight/scale layout: {name}")


def validate_weight_sync(sync: Any) -> None:
    if not isinstance(sync, dict) or sync.get("status") != "complete":
        raise RuntimeError("one completed public SHM worker update receipt is required")
    if (
        sync.get("load_weights_calls") != 1
        or sync.get("worker_update_completions") != 1
        or sync.get("transport_method") != "update_weights_from_shm"
        or sync.get("worker_rank") != 0
        or not isinstance(sync.get("worker_pid"), int)
        or isinstance(sync.get("worker_pid"), bool)
        or sync["worker_pid"] <= 0
    ):
        raise RuntimeError("public SHM update receipt is incomplete or came from the wrong worker")
    total = sync.get("updated_parameter_count")
    if not isinstance(total, int) or isinstance(total, bool) or total <= 0:
        raise RuntimeError("public SHM worker update receipt has no updated parameters")
    buckets = sync.get("bucket_update_counts")
    if not isinstance(buckets, dict):
        raise RuntimeError("public SHM worker update receipt lacks per-bucket evidence")
    count = buckets.get("bucket_count")
    updated = buckets.get("updated_parameter_count_by_bucket")
    key_counts = buckets.get("bucket_meta_key_count_by_bucket")
    key_hashes = buckets.get("bucket_meta_key_sha256_by_bucket")
    byte_sums = buckets.get("bucket_meta_nbytes_sum_by_bucket")
    last_flags = buckets.get("is_last_by_bucket")
    arrays = (updated, key_counts, key_hashes, byte_sums, last_flags)
    if (
        not isinstance(count, int) or isinstance(count, bool) or count < 1
        or any(not isinstance(values, list) or len(values) != count for values in arrays)
    ):
        raise RuntimeError("public SHM worker update bucket evidence is malformed")
    if (
        any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in updated)
        or sum(updated) != total
        or any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in key_counts)
        or any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in byte_sums)
        or any(not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value) for value in key_hashes)
        or any(not isinstance(value, bool) for value in last_flags)
        or last_flags != [False] * (count - 1) + [True]
    ):
        raise RuntimeError("public SHM worker update bucket evidence is inconsistent")


def validate_worker_receipts(
    inventory: Any, sync: Any, *, precision: str = "mxfp4", expected_arm: str | None = None
) -> None:
    validate_worker_inventory(inventory, precision=precision, expected_arm=expected_arm)
    validate_weight_sync(sync)


def worker_inventory_semantics(inventory: dict[str, Any]) -> dict[str, Any]:
    validate_worker_inventory(inventory)
    module_fields = (
        "name", "weight_dtype", "weight_shape", "weight_storage_bytes",
        "mxfp4_2d", "weight_packed", "scale_present", "scale_dtype",
        "scale_shape", "scale_storage_bytes",
    )
    return {
        "precision": inventory["precision"],
        "target_names": list(inventory["target_names"]),
        "selected_layer_names": list(inventory["selected_layer_names"]),
        "precision_quantized_module_count": inventory["precision_quantized_module_count"],
        "modules": [{key: row.get(key) for key in module_fields} for row in inventory["modules"]],
        "lm_head": {
            key: inventory["lm_head"].get(key)
            for key in ("name", "mxfp4_2d", "weight_dtype", "weight_shape", "weight_storage_bytes")
        },
    }


def worker_inventory_semantics_sha256(inventory: dict[str, Any]) -> str:
    return _canonical_sha256(worker_inventory_semantics(inventory))
