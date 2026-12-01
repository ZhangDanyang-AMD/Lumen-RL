"""Canonical Qwen3-8B MXFP4 target inventory derived from pinned model rules."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


MODEL_ID = "Qwen3-8B-Base"
NUM_HIDDEN_LAYERS = 36
TARGET_SUFFIXES = (
    ".self_attn.qkv_proj",
    ".self_attn.o_proj",
    ".mlp.gate_up_proj",
    ".mlp.down_proj",
)
SELECTED_SUFFIXES = (".self_attn.qkv_proj", ".self_attn.o_proj")
SOURCE_PINS = {
    "hf_model_config": {
        "path": "Qwen3-8B-Base asset config.json; runtime path resolved from ModelRunner config.model",
        "sha256": "3bd01d7ad7a2e203ecbbe84e24087a51c6d2a108ee4bcc42d0016bf49564983a",
    },
    "final_config": {
        "path": "outputs/native-final3-mx-v2-terminal-evidence/final-base-longrun.yaml",
        "sha256": "cd9b31f822b06c47535fcf9fb33bb98cbce103316f6278fb144a5681ea28722c",
    },
    "native_refit_main": {
        "path": "work/current-base-probability-outer-v1/native/merged-atom-patch/refit_main.py",
        "sha256": "7885cb7cbb190b7078768b45e44a3cc3ebbe2a4f06597dbfd81474e580017422",
    },
    "native_quant_main": {
        "path": "work/current-base-probability-outer-v1/native/merged-atom-patch/quant_main.py",
        "sha256": "6eb969784d4c2afdffb0aa7e0e45b7a61e92378e659972552b584e7707beda81",
    },
    "weight_updater": {
        "path": "outputs/atom-sleep-source-v1/atom/rollout/weight_updater.py",
        "sha256": "b599eabcb1d21befec0b087dbc99cbced966b0d613da027757cb3322a019832c",
    },
    "native_preflight": {
        "path": "outputs/native-final3-mx-v2-terminal-evidence/merged-atom-patch/native_mxfp4_preflight.py",
        "sha256": "584a65facfa9298e2d32d50b8b11305e6e57a5ceaed8c0b572d1fcaf0374b490",
    },
    "model_runner": {
        "path": "outputs/atom-public-sampling-source-v1/model_engine/model_runner.py",
        "sha256": "e90102f131bf9b163b33c2cb39fcc478c88bf8d40a063474e86af0a8b59bc07f",
    },
}
BASE_CONFIG_FIELDS = {
    "architectures": ["Qwen3ForCausalLM"],
    "num_hidden_layers": 36,
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
}
CROSSCHECK_RECEIPT = {
    "path": "outputs/native-final3-mx-v2-terminal-evidence/online_quant_info_20261129_165042_895883406.json",
    "sha256": "87a00bbe5a3d466742176452211694b77fc62f69ce0584470f83eb497d08a48d",
}


def generated_inventory() -> dict[str, Any]:
    """Generate canonical module names from the pinned 36-layer model recipe."""
    prefixes = [
        f"model.layers.{index}{suffix}"
        for index in range(NUM_HIDDEN_LAYERS)
        for suffix in TARGET_SUFFIXES
    ]
    selected = [
        f"model.layers.{index}{suffix}"
        for index in range(NUM_HIDDEN_LAYERS)
        for suffix in SELECTED_SUFFIXES
    ]
    return {
        "schema": "native-mxfp4-trusted-model-inventory-v1",
        "model_id": MODEL_ID,
        "architecture": {
            "class": "Qwen3ForCausalLM",
            "num_hidden_layers": NUM_HIDDEN_LAYERS,
            "hidden_size": BASE_CONFIG_FIELDS["hidden_size"],
            "intermediate_size": BASE_CONFIG_FIELDS["intermediate_size"],
            "num_attention_heads": BASE_CONFIG_FIELDS["num_attention_heads"],
            "num_key_value_heads": BASE_CONFIG_FIELDS["num_key_value_heads"],
            "head_dim": BASE_CONFIG_FIELDS["head_dim"],
        },
        "base_config_fields": BASE_CONFIG_FIELDS,
        "source_pins": SOURCE_PINS,
        "generation_rule": {
            "mxfp4_target_module_suffixes": list(TARGET_SUFFIXES),
            "selected_qkv_o_suffixes": list(SELECTED_SUFFIXES),
            "weight_parameter_suffix": ".weight",
        },
        "target_names": [f"{prefix}.weight" for prefix in prefixes],
        "selected_layer_names": selected,
        "crosscheck_only": CROSSCHECK_RECEIPT,
    }


def load_trusted_inventory(path: str | Path | None = None) -> dict[str, Any]:
    """Load the checked static artifact and prove it matches the formula."""
    if path is None:
        path = Path(__file__).with_name("native_model_inventory.json")
    with open(path, encoding="utf-8") as inventory_file:
        document = json.load(inventory_file)
    expected = generated_inventory()
    if document != expected:
        raise RuntimeError("native MXFP4 model inventory differs from the pinned formula")
    if len(document["target_names"]) != 144 or len(document["selected_layer_names"]) != 72:
        raise RuntimeError("generated Qwen3-8B MXFP4 inventory has unexpected counts")
    return document

