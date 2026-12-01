"""Offline receipt contract for the Qwen3 M64 fused RMSNorm qualification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


SCHEMA = "m64-fusion-fixed2048-correctness-v2"
EXPECTED_LAYER_INDICES = list(range(36))
EXPECTED_PHASES = ("context2048_timed_1",)
BYTE_FIELDS = ("payload", "scales", "norm_bf16", "residual_bf16", "gateup_gemm_bf16")
EXPECTED_FUSED_WRAPPER_SHA256 = "40c771d7119dda9cea76e6d78137f6f0ed2d16eec33edfb2bf0f41c4905c1b4a"
EXPECTED_QUANT_MAIN_SHA256 = "81ac7e92ec19a7a37340a1852e1107ce86403687ea6143df92dfc7452bff4fb3"
EXPECTED_MODEL_CONFIG_SHA256 = "3bd01d7ad7a2e203ecbbe84e24087a51c6d2a108ee4bcc42d0016bf49564983a"


def _fail(message: str) -> None:
    raise RuntimeError(message)


def validate_receipt(receipt: Any) -> dict[str, Any]:
    """Fail closed on incomplete model ownership, dispatch, or byte checks."""
    if not isinstance(receipt, dict) or receipt.get("schema") != SCHEMA:
        _fail("unsupported M64 fused-model receipt schema")
    if receipt.get("status") != "complete":
        _fail("M64 fused-model receipt is not complete")
    if receipt.get("run_mode") != "verify" or receipt.get("arm") != "B1":
        _fail("receipt is not from the approved verify/B1 diagnostic route")
    if receipt.get("precision") != "mxfp4" or receipt.get("elapsed_time_qualification") != "none":
        _fail("receipt precision or timing classification is invalid")
    route = receipt.get("route")
    expected_flags = {
        "m64_fused_enabled": "1",
        "prequantized_enabled": "1",
        "model_sensitive_rmsnorm": 1,
        "non_shuffle_mxfp4_gemm": "1",
    }
    if not isinstance(route, dict) or any(route.get(key) != value for key, value in expected_flags.items()):
        _fail("receipt route flags do not prove the matched MXFP4 reference mode")
    inventory = receipt.get("model_inventory")
    if not isinstance(inventory, dict):
        _fail("receipt lacks the real loaded model inventory")
    if inventory.get("layer_indices") != EXPECTED_LAYER_INDICES:
        _fail("loaded model inventory does not cover Qwen3 layers 0..35")
    if inventory.get("paired_norm_count") != 36 or inventory.get("mxfp4_gateup_count") != 36:
        _fail("loaded model does not expose exactly 36 paired MXFP4 gate-up consumers")
    if inventory.get("ownership_verified") is not True:
        _fail("real post_attention_layernorm to gate_up_proj ownership was not verified")
    if inventory.get("model_config_sha256") != EXPECTED_MODEL_CONFIG_SHA256:
        _fail("loaded model config differs from the approved Qwen3 Base config")
    dispatch = receipt.get("dispatch")
    if not isinstance(dispatch, dict) or dispatch.get("producer_api") != "aiter.ops.triton.quant.fused_mxfp4_quant.fused_rms_mxfp4_quant":
        _fail("receipt does not identify the reviewed public fused AITER producer")
    if dispatch.get("consumer_api") != "atom.model_ops.linear.LinearBase.forward/gemm_afp4wfp4":
        _fail("receipt does not prove the existing public MXFP4 GEMM consumer")
    if dispatch.get("fused_producer_calls_per_observation") != 36 or dispatch.get("fused_consumer_calls_per_observation") != 36:
        _fail("receipt dispatch counts do not cover all 36 real layers")
    if dispatch.get("producer_source_sha256") != EXPECTED_FUSED_WRAPPER_SHA256:
        _fail("receipt producer source hash differs from the reviewed public wrapper")
    if dispatch.get("candidate_quant_main_sha256") != EXPECTED_QUANT_MAIN_SHA256:
        _fail("receipt candidate source differs from the frozen M64 fusion candidate")
    producer_by_phase = dispatch.get("producer_calls_by_phase")
    consumer_by_phase = dispatch.get("consumer_calls_by_phase")
    if any(not isinstance(values, dict) or values.get(phase) != 36 for values in (producer_by_phase, consumer_by_phase) for phase in EXPECTED_PHASES):
        _fail("receipt per-context fused producer/consumer call counts are incomplete")

    observations = receipt.get("observations")
    if not isinstance(observations, list) or len(observations) != 1:
        _fail("receipt lacks real ReqGraph replay observations")
    by_phase = {row.get("phase"): row for row in observations if isinstance(row, dict)}
    for phase in EXPECTED_PHASES:
        row = by_phase.get(phase)
        if not isinstance(row, dict):
            _fail(f"missing real ReqGraph B64 replay for {phase}")
        if row.get("graph_type") != "ReqGraph" or row.get("graph_key") != [64, 0]:
            _fail(f"{phase} observation is not the real ReqGraph B64 route")
        if row.get("replay_completed") is not True or row.get("graph_segments", 0) <= 0:
            _fail(f"{phase} observation lacks a completed ReqGraph replay")
        layers = row.get("layers")
        if not isinstance(layers, list) or [layer.get("layer_index") for layer in layers] != EXPECTED_LAYER_INDICES:
            _fail(f"{phase} observation does not contain all 36 layers in order")
        for layer in layers:
            if layer.get("producer_dispatch") != "public_fused_rms_mxfp4_quant":
                _fail(f"{phase} layer {layer.get('layer_index')} did not execute the fused producer")
            if layer.get("consumer_dispatch") != "public_gemm_afp4wfp4_prequantized":
                _fail(f"{phase} layer {layer.get('layer_index')} did not execute the existing GEMM consumer")
            if layer.get("producer_api_module") != "aiter.ops.triton.quant.fused_mxfp4_quant":
                _fail(f"{phase} layer {layer.get('layer_index')} did not invoke the reviewed public wrapper module")
            if layer.get("producer_api_source_sha256") != EXPECTED_FUSED_WRAPPER_SHA256:
                _fail(f"{phase} layer {layer.get('layer_index')} ran an unreviewed fused wrapper source")
            checks = layer.get("byte_equal")
            if not isinstance(checks, dict) or any(checks.get(name) is not True for name in BYTE_FIELDS):
                _fail(f"{phase} layer {layer.get('layer_index')} has a missing or non-identical byte comparison")
            finite = layer.get("finite")
            if not isinstance(finite, dict) or any(finite.get(name) is not True for name in ("norm_bf16", "residual_bf16", "gateup_gemm_bf16")):
                _fail(f"{phase} layer {layer.get('layer_index')} contains a non-finite or unchecked BF16 output")
    return receipt


def validate_file(path: str | Path) -> dict[str, Any]:
    receipt_path = Path(path)
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RuntimeError(f"cannot read M64 fused-model receipt: {error}") from error
    return validate_receipt(receipt)
