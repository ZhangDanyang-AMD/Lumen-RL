"""Private batch-one, T=1 teacher-forced logits endpoint for native MXFP4.

The module is default-off.  It consumes one private ``mx-logprob-triad-schedule-v1``
schedule, checks the real ATOM worker inputs, stores full logits only below the
run's private scratch root, and writes hash-only receipts.  It deliberately has
no dependency on the V9 synthetic/C4 hook: the native recipe and T=1 sampling
contract are represented directly.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import re
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


CONFIG_ENV = "LUMEN_MX_LOGPROB_TRIAD_B_CONFIG"
GRAPH_RECEIPT_DIR_ENV = "LUMEN_MX_LOGPROB_TRIAD_GRAPH_RECEIPT_DIR"
B_OUTPUT_ROOT_ENV = "LUMEN_MX_LOGPROB_TRIAD_B_OUTPUT_ROOT"
PHASE_FILE_ENV = "NATIVE_MXFP4_MODEL_GATE_PHASE_FILE"
ACTIVE_PHASE = "teacher_forced"
ATTEMPT_ID_ENV = "TRIAD_ATTEMPT_ID"
SCHEMA = "mx-logprob-triad-schedule-v1"
ARM = "mxfp4_native"
STATE_ATTR = "_lumen_mx_logprob_triad_b1_state"
PATCH_MARKER = "_lumen_mx_logprob_triad_b1_installed"
GRAPH_PATCH_MARKER = "_lumen_mx_logprob_triad_reqgraph_observed"
ID_KEYS = (
    "checkpoint_identity_sha256",
    "model_config_sha256",
    "runtime_identity_sha256",
    "tokenizer_identity_sha256",
)
NATIVE_ENV = {
    "LUMENRL_ATOM_OP_ALIGNMENT": "0",
    "LUMEN_ATOM_MAIN_AITER_COMPAT": "0",
    "LUMEN_ATOM_NATIVE_MXFP4_GRAPH": "1",
    "LUMEN_ATOM_MXFP4_2D": "1",
    "ATOM_FORCE_ATTN_TRITON": "0",
    "ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM": "1",
    "LUMEN_FAST_QUANT_DISPATCH": "1",
}
CAPTURE_SIZE_KEYS = {"cudagraph_capture_sizes", "cuda_graph_capture_sizes"}


def token_ids_sha256(token_ids: Sequence[int]) -> str:
    """Hash token IDs using the run driver's little-endian uint32 encoding."""
    payload = bytearray()
    for value in token_ids:
        if type(value) is not int or value < 0 or value > 0xFFFFFFFF:
            raise ValueError("token IDs must be unsigned 32-bit integers")
        payload.extend(struct.pack("<I", value))
    return hashlib.sha256(payload).hexdigest()


def canonical_json_sha256(value: Mapping[str, Any]) -> str:
    body = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _walk_dicts(value: Any):
    if isinstance(value, Mapping):
        yield value
        for nested in value.values():
            yield from _walk_dicts(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            yield from _walk_dicts(nested)


def _find_capture_sizes(serving_config: Mapping[str, Any]) -> list[int]:
    matches: list[list[int]] = []
    for row in _walk_dicts(serving_config):
        for key in CAPTURE_SIZE_KEYS:
            if key in row:
                value = row[key]
                if not isinstance(value, list) or any(type(x) is not int for x in value):
                    raise ValueError(f"{key} must be an integer list")
                matches.append(value)
    if not matches or any(value != matches[0] for value in matches[1:]):
        raise ValueError("serving_config must contain one consistent CUDA graph capture-size list")
    return matches[0]


def _find_native_env(serving_config: Mapping[str, Any]) -> dict[str, str]:
    found: dict[str, str] = {}
    for row in _walk_dicts(serving_config):
        for name in NATIVE_ENV:
            if name in row:
                value = row[name]
                if isinstance(value, bool):
                    value = "1" if value else "0"
                found[name] = str(value)
    if found != NATIVE_ENV:
        missing = sorted(set(NATIVE_ENV) - set(found))
        wrong = {key: found[key] for key in set(found) & set(NATIVE_ENV) if found[key] != NATIVE_ENV[key]}
        raise ValueError(f"serving_config does not prove the pinned native MXFP4 recipe: missing={missing}, wrong={wrong}")
    return found


def validate_schedule(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the shared private A/B schedule without logging token contents."""
    if not isinstance(config, Mapping) or config.get("schema") != SCHEMA:
        raise ValueError(f"schedule schema must be {SCHEMA!r}")
    if config.get("arm") != ARM:
        raise ValueError(f"B endpoint requires arm={ARM!r}; C4 and aligned recipes are unsupported")
    run_id = config.get("run_id")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", run_id) or run_id in {".", ".."}:
        raise ValueError("run_id must be a simple path component")
    root_value = config.get("scratch_root")
    if not isinstance(root_value, str) or not root_value:
        raise ValueError("scratch_root is required")
    root = Path(root_value).expanduser().resolve()
    if not root.is_absolute():
        raise ValueError("scratch_root must be absolute")

    prompt = config.get("prompt_token_ids")
    response = config.get("response_token_ids")
    if not isinstance(prompt, list) or not isinstance(response, list) or not prompt or not response:
        raise ValueError("prompt_token_ids and response_token_ids must be non-empty arrays")
    # Check type/range before any hash or path work.
    token_ids_sha256(prompt)
    token_ids_sha256(response)
    if len(response) > 256:
        raise ValueError("response_token_ids exceeds max_new_tokens=256")
    eos = config.get("eos_token_id")
    if type(eos) is not int or eos < 0 or eos > 0xFFFFFFFF:
        raise ValueError("eos_token_id must be an unsigned 32-bit integer")
    has_eos = eos in response
    if (has_eos and (response[-1] != eos or eos in response[:-1])) or (
        not has_eos and len(response) != 256
    ):
        raise ValueError("response schedule must stop at its first EOS or reach the 256-token cap")
    if config.get("prompt_token_ids_sha256") != token_ids_sha256(prompt):
        raise ValueError("prompt token ID hash mismatch")
    if config.get("response_token_ids_sha256") != token_ids_sha256(response):
        raise ValueError("response token ID hash mismatch")
    mask = config.get("attention_mask")
    if (
        not isinstance(mask, list)
        or len(mask) != len(prompt) + len(response)
        or any(type(value) is not int or value not in (0, 1) for value in mask)
        or any(value != 1 for value in mask)
    ):
        raise ValueError("batch-one serving schedule requires an all-one full-sequence attention_mask")

    if config.get("temperature") != 1.0 or type(config.get("temperature")) not in (int, float):
        raise ValueError("temperature must be 1.0")
    if type(config.get("top_k")) is not int or config.get("top_k") != -1:
        raise ValueError("top_k must be -1 (disabled)")
    if config.get("top_p") != 1.0 or type(config.get("top_p")) not in (int, float):
        raise ValueError("top_p must be 1.0 (disabled)")
    if type(config.get("max_new_tokens")) is not int or config["max_new_tokens"] != 256:
        raise ValueError("max_new_tokens must be 256")

    identities = config.get("identity")
    if not isinstance(identities, Mapping) or set(identities) != set(ID_KEYS):
        raise ValueError(f"identity must contain exactly {', '.join(ID_KEYS)}")
    if any(not _is_sha256(identities.get(key)) for key in ID_KEYS):
        raise ValueError("identity values must be lowercase SHA-256 digests")
    checkpoint_manifest = config.get("checkpoint_manifest")
    if not isinstance(checkpoint_manifest, Mapping):
        raise ValueError("checkpoint_manifest is required to bind local config/index/shard hashes")
    checkpoint_artifacts = checkpoint_manifest.get("artifacts")
    checkpoint_shards = checkpoint_manifest.get("shards")
    if not isinstance(checkpoint_artifacts, Mapping) or not isinstance(checkpoint_shards, Mapping) or not checkpoint_shards:
        raise ValueError("checkpoint_manifest must contain artifact and shard SHA-256 maps")
    if set(checkpoint_artifacts) not in ({"config.json"}, {"config.json", "model.safetensors.index.json"}):
        raise ValueError("checkpoint_manifest artifacts must include config and optional safetensors index")
    if any(not _is_sha256(value) for value in list(checkpoint_artifacts.values()) + list(checkpoint_shards.values())):
        raise ValueError("checkpoint_manifest contains an invalid SHA-256")
    checkpoint_identity = canonical_json_sha256({
        "artifacts": dict(checkpoint_artifacts),
        "shards": dict(checkpoint_shards),
    })
    if identities["checkpoint_identity_sha256"] != checkpoint_identity:
        raise ValueError("checkpoint_identity_sha256 does not bind checkpoint_manifest")
    if identities["model_config_sha256"] != checkpoint_artifacts["config.json"]:
        raise ValueError("model_config_sha256 differs from checkpoint config artifact")
    runtime_manifest = config.get("runtime_identity_manifest")
    if not isinstance(runtime_manifest, Mapping) or canonical_json_sha256(runtime_manifest) != identities["runtime_identity_sha256"]:
        raise ValueError("runtime_identity_sha256 does not bind runtime_identity_manifest")
    tokenizer_files = config.get("tokenizer_files_sha256")
    if not isinstance(tokenizer_files, Mapping) or not tokenizer_files or any(not _is_sha256(value) for value in tokenizer_files.values()):
        raise ValueError("tokenizer_files_sha256 must be a non-empty relative-path hash map")
    if canonical_json_sha256(tokenizer_files) != identities["tokenizer_identity_sha256"]:
        raise ValueError("tokenizer_identity_sha256 does not bind tokenizer_files_sha256")
    serving = config.get("serving_config")
    if not isinstance(serving, Mapping):
        raise ValueError("serving_config must be a complete JSON object")
    serving_sha = config.get("serving_config_sha256")
    if not _is_sha256(serving_sha) or canonical_json_sha256(serving) != serving_sha:
        raise ValueError("serving_config canonical JSON hash mismatch")
    serving_semantic_sha = config.get("serving_config_semantic_sha256")
    serving_semantic = {key: value for key, value in serving.items() if key != "effective_engine_config_raw"}
    if not _is_sha256(serving_semantic_sha) or canonical_json_sha256(serving_semantic) != serving_semantic_sha:
        raise ValueError("serving_config semantic JSON hash mismatch")
    effective_config = serving.get("effective_engine_config")
    if not isinstance(effective_config, Mapping) or effective_config.get("true_vocab_size", 0) not in (0, None):
        raise ValueError("native serving config must keep true_vocab_size masking disabled")
    capture_sizes = _find_capture_sizes(serving)
    expected_sizes = list(range(1, 65))
    if capture_sizes != expected_sizes:
        raise ValueError("native serving graph sizes must be exactly 1..64")
    if type(config.get("serving_graph_size")) is not int or config["serving_graph_size"] != max(capture_sizes):
        raise ValueError("serving_graph_size must derive to 64 from capture sizes 1..64")
    native_env = _find_native_env(serving)

    return {
        **dict(config),
        "scratch_root": str(root),
        "prompt_token_ids": list(prompt),
        "response_token_ids": list(response),
        "attention_mask": list(mask),
        "identity": dict(identities),
        "checkpoint_manifest": dict(checkpoint_manifest),
        "runtime_identity_manifest": dict(runtime_manifest),
        "tokenizer_files_sha256": dict(tokenizer_files),
        "serving_config": dict(serving),
        "_native_env": native_env,
        "_serving_graph_capture_sizes": capture_sizes,
    }


@dataclass(frozen=True)
class PrivateOutputs:
    run_dir: Path
    logits_path: Path
    receipt_path: Path
    graph_receipt_dir: Path


def prepare_private_outputs(config: Mapping[str, Any], *, output_root: str | Path | None = None) -> PrivateOutputs:
    root = Path(output_root).resolve() if output_root is not None else Path(config["scratch_root"]).resolve()
    run_dir = (root / str(config["run_id"])).resolve()
    if run_dir.parent != root:
        raise ValueError("run directory escaped scratch_root")
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(run_dir, 0o700)
    except OSError:
        pass
    outputs = PrivateOutputs(
        run_dir=run_dir,
        logits_path=run_dir / "b.sampler-input-logits.npy",
        receipt_path=run_dir / "b.receipt.json",
        graph_receipt_dir=run_dir / "graph-receipts",
    )
    if any(path.exists() for path in (outputs.logits_path, outputs.receipt_path)):
        raise FileExistsError("refusing to overwrite existing private B logits or receipt")
    outputs.graph_receipt_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(outputs.graph_receipt_dir, 0o700)
    except OSError:
        pass
    return outputs


def _values(value: Any) -> list[Any]:
    if hasattr(value, "detach"):
        value = value.detach()
        if hasattr(value, "reshape"):
            value = value.reshape(-1)
        if hasattr(value, "to"):
            try:
                value = value.to("cpu")
            except (TypeError, RuntimeError):
                pass
        if hasattr(value, "tolist"):
            value = value.tolist()
    elif hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        out: list[Any] = []
        for item in value:
            out.extend(_values(item) if isinstance(item, (list, tuple)) or hasattr(item, "tolist") else [item])
        return out
    return [value]


def _tensor_values(value: Any, count: int) -> list[int]:
    values = _values(value)[:count]
    try:
        return [int(item) for item in values]
    except (TypeError, ValueError) as exc:
        raise RuntimeError("ModelRunner token/position metadata is not integer-valued") from exc


def _scalar_values(value: Any) -> list[float]:
    if value is None:
        return []
    values = _values(value)
    try:
        return [float(item) for item in values]
    except (TypeError, ValueError) as exc:
        raise RuntimeError("sampling argument is not scalar-valued") from exc


def _typed_json(value: Any) -> Any:
    if value is None or type(value) in (str, int, float, bool):
        return {"type": type(value).__name__, "value": value}
    if isinstance(value, tuple):
        return {"type": "tuple", "items": [_typed_json(item) for item in value]}
    if isinstance(value, list):
        return {"type": "list", "items": [_typed_json(item) for item in value]}
    if isinstance(value, Mapping) and all(isinstance(key, str) for key in value):
        return {"type": "dict", "items": {key: _typed_json(item) for key, item in sorted(value.items())}}
    raise RuntimeError(f"unsupported ReqGraph key/phase type: {type(value).__name__}")


def _write_graph_event(receipt_dir: Path, row: Mapping[str, Any]) -> None:
    path = receipt_dir / f"worker-r{os.environ.get('RANK', 'unknown')}-p{os.getpid()}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(descriptor, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(row), sort_keys=True, separators=(",", ":")) + "\n")
        stream.flush()


def _current_phase() -> str:
    marker = os.environ.get(PHASE_FILE_ENV)
    if marker:
        try:
            return Path(marker).read_text(encoding="utf-8").strip()
        except OSError:
            return "unmarked"
    return "unmarked"


def install_req_graph_observer(
    module: Any,
    *,
    receipt_dir: str | Path,
    run_id: str,
    serving_graph_size: int = 64,
    expected_source_sha256: str | None = None,
) -> bool:
    """Observe successful record/replay events for the actual B=1 request key.

    ``ReqGraph`` inherits ``TokenGraph`` in the pinned ATOM implementation, so
    wrapping the common class records both graph objects without modifying
    graph execution.  The same installer and reader are available to arm A.
    """
    # Restrict graph evidence to ReqGraph.  TokenGraph is a different request
    # path and must never be counted as a successful serving decode replay.
    graph_cls = getattr(module, "ReqGraph", None)
    if graph_cls is None or getattr(graph_cls, GRAPH_PATCH_MARKER, False):
        return False
    original_record = getattr(graph_cls, "record", None)
    original_replay = getattr(graph_cls, "replay", None)
    key_fn = getattr(graph_cls, "key", None)
    if not callable(original_record) or not callable(original_replay) or not callable(key_fn):
        raise RuntimeError("pinned native ReqGraph record/replay/key API is unavailable")
    source_file = getattr(__import__("inspect"), "getsourcefile")(graph_cls)
    source_path = Path(source_file or "").resolve()
    if not source_path.is_file():
        raise RuntimeError("native ReqGraph source file is unavailable")
    graph_source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if expected_source_sha256 is not None and graph_source_sha256 != expected_source_sha256:
        raise RuntimeError("native ReqGraph source differs from the run-pinned region_graph SHA-256")
    output_dir = Path(receipt_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(output_dir, 0o700)
    except OSError:
        pass
    request_bucket = None

    def resolve_key():
        nonlocal request_bucket
        if request_bucket is None:
            from atom.utils.forward_context import request_bucket as resolve_request_bucket

            request_bucket = resolve_request_bucket(1, 1)
        return request_bucket

    def maybe_write(self, event: str, key: Any, phase: Any) -> None:
        expected_key = resolve_key()
        if key != expected_key:
            return
        entry = getattr(self, "_buckets", {}).get((phase, key))
        if entry is None or not isinstance(entry, tuple) or not entry:
            raise RuntimeError("successful batch-one ReqGraph call has no stored bucket")
        segment_count = int(getattr(entry[0], "num_segments", 0))
        if segment_count <= 0:
            raise RuntimeError("successful batch-one ReqGraph call has no completed graph segments")
        _write_graph_event(output_dir, {
            "schema": "mx-logprob-triad-native-reqgraph-event-v1",
            "event": event,
            "experiment_phase": _current_phase(),
            "run_id": run_id,
            "attempt_id": os.environ.get(ATTEMPT_ID_ENV),
            "arm": ARM,
            "pid": os.getpid(),
            "rank": os.environ.get("RANK", os.environ.get("LOCAL_RANK", "unknown")),
            "graph_object_id": id(self),
            "graph_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "key": _typed_json(key),
            "batch_one_request_key": _typed_json(expected_key),
            "phase": _typed_json(phase),
            "serving_graph_size": serving_graph_size,
            "segments": segment_count,
            "time_ns": time.time_ns(),
            "graph_source_sha256": graph_source_sha256,
            "runtime_environment": {name: os.environ.get(name) for name in NATIVE_ENV},
        })

    @functools.wraps(original_record)
    def record(self, forward, args=(), kwargs=None, key=None, phase=None):
        actual_key = self.key(args, kwargs or {}) if key is None else key
        result = original_record(self, forward, args=args, kwargs=kwargs, key=key, phase=phase)
        maybe_write(self, "graph_record_success", actual_key, phase)
        return result

    @functools.wraps(original_replay)
    def replay(self, args=(), kwargs=None, key=None, phase=None):
        actual_key = self.key(args, kwargs or {}) if key is None else key
        result = original_replay(self, args=args, kwargs=kwargs, key=key, phase=phase)
        maybe_write(self, "graph_replay_success", actual_key, phase)
        return result

    graph_cls.record = record
    graph_cls.replay = replay
    setattr(graph_cls, GRAPH_PATCH_MARKER, True)
    return True


def read_graph_receipts(receipt_dir: str | Path, *, run_id: str, pid: int | None = None,
                        attempt_id: str | None = None) -> list[dict[str, Any]]:
    """Read-only helper for A/B report assembly; returns event rows, never IDs."""
    root = Path(receipt_dir).resolve()
    rows: list[dict[str, Any]] = []
    if not root.is_dir():
        return rows
    for path in sorted(root.glob("worker-*.jsonl")):
        if path.resolve().parent != root:
            raise RuntimeError("graph receipt path escaped its private directory")
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("schema") != "mx-logprob-triad-native-reqgraph-event-v1" or row.get("run_id") != run_id:
                continue
            if pid is not None and row.get("pid") != pid:
                continue
            if attempt_id is not None and row.get("attempt_id") != attempt_id:
                continue
            rows.append(row)
    return rows


class BatchOneRunState:
    def __init__(self, config: dict[str, Any], *, topology: Mapping[str, int], is_writer: bool):
        import numpy as np

        self.np = np
        self.config = config
        self.topology = dict(topology)
        self.is_writer = bool(is_writer)
        self.prompt = config["prompt_token_ids"]
        self.targets = config["response_token_ids"]
        output_root = os.environ.get(B_OUTPUT_ROOT_ENV)
        self.output_paths = prepare_private_outputs(config, output_root=output_root) if is_writer else None
        self.sampled_steps = 0
        self.returned_steps = 0
        self.decode_forwards = 0
        self.prefill_forwards = 0
        self.prefill_verified = False
        self.is_deferred_out = False
        self.deferred_first_output_empty = False
        self.final_drain_seen = False
        self.drain_pending = False
        self.current_forward_is_drain = False
        self.metadata: list[dict[str, Any]] = []
        self.logits = None
        self.logits_vocab_size: int | None = None
        self.actual_token_ids: list[int] = []
        self.worker_pid = os.getpid()

    def _record_metadata(self, row: dict[str, Any]) -> None:
        self.metadata.append(row)

    def verify_inputs(self, input_ids: Any, batch: Any, context: Any) -> None:
        scheduled = int(context.scheduled_tokens)
        actual = _tensor_values(input_ids, scheduled)
        positions = _tensor_values(getattr(context, "positions", None), scheduled)
        if scheduled <= 0 or len(actual) != scheduled or len(positions) != scheduled:
            raise RuntimeError("scheduled input/position tensor has an unexpected layout")
        rows = int(context.scheduled_bs)
        running = int(context.running_bs)
        if rows != 1 or running != 1:
            raise RuntimeError("batch-one schedule requires scheduled_bs=running_bs=1")

        if bool(context.is_prefill):
            if self.prefill_verified:
                raise RuntimeError("prompt was split across multiple prefill forwards")
            if scheduled != len(self.prompt) or actual != self.prompt:
                raise RuntimeError("worker prefill input IDs differ from the private prompt schedule")
            if positions != list(range(len(self.prompt))):
                raise RuntimeError("worker prefill positions differ from the prompt schedule")
            self.prefill_verified = True
            self.prefill_forwards += 1
        else:
            if not self.prefill_verified:
                raise RuntimeError("decode began before the prompt schedule was verified")
            if self.is_deferred_out:
                if self.decode_forwards >= len(self.targets):
                    raise RuntimeError("deferred decode ran beyond the response schedule")
                is_final_drain = self.sampled_steps == len(self.targets)
                if is_final_drain:
                    if self.returned_steps != len(self.targets) - 1 or self.final_drain_seen:
                        raise RuntimeError("deferred final drain is missing a prior token or was already used")
                elif self.sampled_steps != self.decode_forwards + 1:
                    raise RuntimeError("deferred decode is not aligned with the sampled response schedule")
            else:
                if self.decode_forwards >= len(self.targets) - 1:
                    raise RuntimeError("decode ran beyond the response schedule or after EOS")
                is_final_drain = False
            expected_token = self.targets[self.decode_forwards]
            expected_position = len(self.prompt) + self.decode_forwards
            if scheduled != 1 or actual != [expected_token]:
                raise RuntimeError("worker decode input differs from the preceding teacher-forced response ID")
            if positions != [expected_position]:
                raise RuntimeError("worker decode position differs from the teacher-forced response schedule")
            self.decode_forwards += 1
            self.current_forward_is_drain = is_final_drain
            self.drain_pending = is_final_drain

        forward_mode = getattr(context, "forward_mode", None)
        self._record_metadata({
            "forward_index": len(self.metadata),
            "is_prefill": bool(context.is_prefill),
            "forward_kind": (
                "prefill" if bool(context.is_prefill)
                else "deferred_output_drain" if self.current_forward_is_drain
                else "decode"
            ),
            "scheduled_sequences": rows,
            "scheduled_tokens": scheduled,
            "running_sequences": running,
            "input_ids_sha256": token_ids_sha256(actual),
            "positions_sha256": token_ids_sha256(positions),
            "position_first": positions[0],
            "position_last": positions[-1],
            "used_graph": bool(getattr(forward_mode, "use_cudagraph", False)),
            "forward_start_ns": time.time_ns(),
        })

    def _verify_sampling(self, args: tuple[Any, ...]) -> None:
        temperatures, top_ks, top_ps, all_greedy = args[:4]
        temp_values = _scalar_values(temperatures)
        if not temp_values or any(not math.isclose(value, 1.0, rel_tol=0.0, abs_tol=1e-7) for value in temp_values):
            raise RuntimeError("B endpoint requires temperature=1.0 for every live sequence")
        if top_ks is not None:
            topk_values = _scalar_values(top_ks)
            if not topk_values or any(value != -1.0 for value in topk_values):
                raise RuntimeError("B endpoint requires top_k=-1 (disabled)")
        if top_ps is not None:
            topp_values = _scalar_values(top_ps)
            if not topp_values or any(value != 1.0 for value in topp_values):
                raise RuntimeError("B endpoint requires top_p=1.0 (disabled)")
        if bool(all_greedy):
            raise RuntimeError("temperature=1.0 schedule must use the stochastic sampling branch")

    def capture_and_force(self, batch: Any, logits: Any, args: tuple[Any, ...]):
        import torch

        if self.drain_pending:
            raise RuntimeError("deferred output drain must not capture or force an extra logit row")
        if not self.prefill_verified:
            raise RuntimeError("cannot capture logits before verifying the private prompt")
        if self.sampled_steps >= len(self.targets):
            raise RuntimeError("sampling ran beyond the private response schedule")
        if logits is None or getattr(logits, "ndim", None) != 2 or int(logits.shape[0]) != 1:
            raise RuntimeError("ModelRunner must return one full-logit row for batch one")
        finite_mask = torch.isfinite(logits[0]).detach().to("cpu").tolist()
        finite_mask = [bool(value) for value in finite_mask]
        finite_count = sum(finite_mask)
        if finite_count <= 0 or bool(torch.isnan(logits).any().item()):
            raise RuntimeError("ModelRunner logits have no finite support or contain NaN")
        if bool(torch.isposinf(logits).any().item()):
            raise RuntimeError("ModelRunner logits contain positive infinity")
        self._verify_sampling(args)
        vocab_size = int(logits.shape[1])
        effective_config = self.config["serving_config"].get("effective_engine_config", {})
        configured_true_vocab_size = effective_config.get("true_vocab_size", 0)
        if configured_true_vocab_size in (0, None) and finite_count != vocab_size:
            raise RuntimeError("unmasked native sampler-input logits must have full finite padded-vocabulary support")
        target = int(self.targets[self.sampled_steps])
        if target >= vocab_size:
            raise RuntimeError("scheduled response ID is outside the actual serving logit support")
        if not finite_mask[target]:
            raise RuntimeError("scheduled response token is excluded by the actual serving sampler support")
        sampler_support_width = max(index for index, value in enumerate(finite_mask) if value) + 1
        support_is_prefix = all(finite_mask[:sampler_support_width]) and not any(finite_mask[sampler_support_width:])
        if self.logits_vocab_size is not None and self.logits_vocab_size != vocab_size:
            raise RuntimeError("actual serving logit support width changed during the response")
        self.logits_vocab_size = vocab_size
        if self.is_writer:
            if self.logits is None:
                self.logits = self.np.lib.format.open_memmap(
                    self.output_paths.logits_path,
                    mode="w+",
                    dtype=self.np.float32,
                    shape=(len(self.targets), vocab_size),
                )
                try:
                    os.chmod(self.output_paths.logits_path, 0o600)
                except OSError:
                    pass
            self.logits[self.sampled_steps] = logits[0].detach().float().contiguous().to("cpu").numpy()

        forced_logits = torch.full_like(logits, torch.finfo(logits.dtype).min)
        forced_logits[:, target] = 0
        self.metadata[self.sampled_steps].update({
            "forward_end_ns": time.time_ns(),
            "sample_step": self.sampled_steps,
            "sample_rows": 1,
            "target_token_id_sha256": token_ids_sha256([target]),
            "logit_support_width": vocab_size,
            "sampler_support_count": finite_count,
            "sampler_support_width": sampler_support_width,
            "sampler_support_is_contiguous_prefix": support_is_prefix,
        })
        return forced_logits

    def record_sampled_output(self, result: Any, *, final_drain: bool = False) -> bool:
        if self.final_drain_seen:
            raise RuntimeError("ATOM returned output after the deferred final drain")
        token_ids = getattr(result, "token_ids", None)
        if token_ids is None and isinstance(result, Mapping):
            token_ids = result.get("token_ids")
        if token_ids is None:
            raise RuntimeError("ATOM postprocess result does not expose sampled token_ids")
        result_deferred = getattr(result, "is_deferred_out", None)
        if result_deferred is not None and bool(result_deferred) != self.is_deferred_out:
            raise RuntimeError("ATOM postprocess deferred-output mode changed during the response")
        try:
            actual = [int(value) for value in _values(token_ids)]
        except (TypeError, ValueError) as exc:
            raise RuntimeError("ATOM postprocess token IDs are not integer-valued") from exc
        if not actual:
            if (
                self.is_deferred_out
                and not final_drain
                and self.sampled_steps == 1
                and self.returned_steps == 0
                and self.prefill_forwards == 1
                and self.decode_forwards == 0
            ):
                self.deferred_first_output_empty = True
                if self.metadata:
                    self.metadata[-1]["deferred_output_empty"] = True
                    self.metadata[-1]["forward_end_ns"] = time.time_ns()
                return False
            raise RuntimeError("deferred output was empty outside the initial prefill result")
        if len(actual) != 1:
            raise RuntimeError("ATOM postprocess must return exactly one response token")
        if final_drain:
            if (
                not self.is_deferred_out
                or not self.current_forward_is_drain
                or not self.drain_pending
                or self.sampled_steps != len(self.targets)
                or self.returned_steps != len(self.targets) - 1
                or self.decode_forwards != len(self.targets)
            ):
                raise RuntimeError("unexpected, missing, or duplicate deferred final drain")
        elif self.is_deferred_out and (self.current_forward_is_drain or self.drain_pending):
            raise RuntimeError("deferred final drain output must be explicitly identified")
        if self.returned_steps >= len(self.targets):
            raise RuntimeError("ATOM returned more tokens than the private response schedule")
        expected = self.targets[self.returned_steps]
        if actual != [expected]:
            raise RuntimeError("T=1 postprocess did not return the forced response token")
        self.actual_token_ids.extend(actual)
        self.returned_steps += 1
        if self.metadata:
            self.metadata[-1]["returned_token_id_sha256"] = token_ids_sha256(actual)
            self.metadata[-1]["forward_end_ns"] = time.time_ns()
        if final_drain:
            self.final_drain_seen = True
            self.drain_pending = False
            if self.metadata:
                self.metadata[-1]["deferred_output_drain_returned_token"] = True
        return True

    def _receipt_forward_sections(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        sample_rows = [row for row in self.metadata if type(row.get("sample_step")) is int]
        if (
            len(sample_rows) != self.sampled_steps
            or [row["sample_step"] for row in sample_rows] != list(range(self.sampled_steps))
        ):
            raise RuntimeError("B receipt sample rows do not match the scheduled sampler steps")
        drain_rows = [
            row for row in self.metadata
            if row.get("forward_kind") == "deferred_output_drain"
        ]
        if self.is_deferred_out:
            if len(drain_rows) != 1 or not self.final_drain_seen:
                raise RuntimeError("B receipt must contain exactly one completed deferred output drain")
        elif drain_rows or self.final_drain_seen:
            raise RuntimeError("B receipt cannot contain a deferred drain for synchronous output")
        drain_receipt = {
            "is_deferred_out": self.is_deferred_out,
            "forward_count": len(drain_rows),
            "numeric_sample_steps_excluded": True,
            "forward_metadata": dict(drain_rows[0]) if drain_rows else None,
        }
        return [dict(row) for row in sample_rows], drain_receipt

    def complete(self) -> None:
        if self.sampled_steps != len(self.targets):
            raise RuntimeError("B endpoint did not produce the complete response schedule")
        expected_decodes = len(self.targets) if self.is_deferred_out else len(self.targets) - 1
        if self.prefill_forwards != 1 or self.decode_forwards != expected_decodes:
            raise RuntimeError("B endpoint prefill/decode forward counts do not match the response schedule")
        if self.is_deferred_out and (not self.final_drain_seen or self.drain_pending):
            raise RuntimeError("B endpoint did not complete the required deferred output drain")
        if not self.is_deferred_out and self.final_drain_seen:
            raise RuntimeError("synchronous-output endpoint cannot complete a deferred output drain")
        if self.returned_steps != len(self.targets):
            raise RuntimeError("B endpoint did not return the complete response schedule")
        if self.actual_token_ids != self.targets:
            raise RuntimeError("ATOM returned tokens differ from the private A response schedule")
        sample_forward_rows, drain_receipt = self._receipt_forward_sections()
        if not self.is_writer:
            return
        if self.logits is None:
            raise RuntimeError("designated B logits writer captured no full-logit rows")
        self.logits.flush()
        self.logits = None
        graph_dir = self.output_paths.graph_receipt_dir
        graph_rows = [
            row for row in read_graph_receipts(
                graph_dir, run_id=self.config["run_id"], pid=self.worker_pid,
                attempt_id=os.environ.get(ATTEMPT_ID_ENV),
            ) if row.get("experiment_phase") == ACTIVE_PHASE
        ]
        decode_rows = [row for row in self.metadata if row.get("is_prefill") is False]
        graph_record_count = sum(row.get("event") == "graph_record_success" for row in graph_rows)
        graph_replays = [row for row in graph_rows if row.get("event") == "graph_replay_success"]
        used_graph_decodes = sum(row.get("used_graph") is True for row in decode_rows)
        if (
            self.decode_forwards <= 0
            or used_graph_decodes != self.decode_forwards
            or graph_record_count < 1
        ):
            raise RuntimeError("B endpoint did not use a successfully recorded batch-one ReqGraph for every decode")
        replay_matches = []
        for decode in decode_rows:
            start_ns = int(decode["forward_start_ns"])
            end_ns = int(decode.get("forward_end_ns", 0))
            matches = [row for row in graph_replays if start_ns <= int(row.get("time_ns", 0)) <= end_ns]
            if len(matches) != 1 or int(matches[0].get("segments", 0)) <= 0:
                raise RuntimeError("each batch-one decode must match one successful segmented ReqGraph replay")
            replay_matches.extend(matches)
        graph_replay_count = len(replay_matches)
        if graph_replay_count != self.decode_forwards:
            raise RuntimeError("ReqGraph replay count differs from the teacher-forced decode count")
        receipt = {
            "schema": "mx-logprob-triad-b1-receipt-v1",
            "status": "complete",
            "run_id": self.config["run_id"],
            "arm": ARM,
            "batch_size": 1,
            "sampling": {"temperature": 1.0, "top_k": -1, "top_p": 1.0, "max_new_tokens": 256},
            "prompt_token_ids_sha256": self.config["prompt_token_ids_sha256"],
            "response_token_ids_sha256": self.config["response_token_ids_sha256"],
            "attention_mask_sha256": hashlib.sha256(bytes(self.config["attention_mask"])).hexdigest(),
            "identity": self.config["identity"],
            "checkpoint_manifest": self.config["checkpoint_manifest"],
            "runtime_identity_manifest": self.config["runtime_identity_manifest"],
            "tokenizer_files_sha256": self.config["tokenizer_files_sha256"],
            "serving_config_sha256": self.config["serving_config_sha256"],
            "serving_graph_capture_sizes": self.config["_serving_graph_capture_sizes"],
            "serving_graph_size": 64,
            "actual_logit_support_width": self.logits_vocab_size,
            "logits_semantics": "RLHFModelRunner postprocess sampler-input logits after any configured true-vocabulary masking",
            "sampler_support": {
                "width_by_forward": [row.get("sampler_support_width") for row in self.metadata if "sample_step" in row],
                "finite_count_by_forward": [row.get("sampler_support_count") for row in self.metadata if "sample_step" in row],
                "contiguous_prefix_by_forward": [row.get("sampler_support_is_contiguous_prefix") for row in self.metadata if "sample_step" in row],
            },
            "logit_shape": [len(self.targets), self.logits_vocab_size],
            "logits_file": self.output_paths.logits_path.name,
            "logits_sha256": _sha256_file(self.output_paths.logits_path),
            "returned_response_token_count": len(self.actual_token_ids),
            "returned_response_token_ids_sha256": token_ids_sha256(self.actual_token_ids),
            "returned_response_steps": self.returned_steps,
            "deferred_output": {
                "enabled": self.is_deferred_out,
                "initial_prefill_output_empty": self.deferred_first_output_empty,
                "sampled_steps": self.sampled_steps,
                "returned_steps": self.returned_steps,
                "final_drain_forwards": int(self.final_drain_seen),
            },
            "deferred_output_drain": drain_receipt,
            "eos_token_id_sha256": token_ids_sha256([self.config["eos_token_id"]]),
            "worker_pid": self.worker_pid,
            "parallel_topology": self.topology,
            "prefill_forwards": self.prefill_forwards,
            "decode_forwards": self.decode_forwards,
            "sample_steps": self.sampled_steps,
            "graph_observation": {
                "schema": "mx-logprob-triad-native-reqgraph-event-v1",
                "receipt_dir": str(graph_dir),
                "record_events": graph_record_count,
                "replay_events": graph_replay_count,
                "graph_routed_decode_forwards": used_graph_decodes,
            },
            "per_forward": sample_forward_rows,
        }
        _write_json_atomic(self.output_paths.receipt_path, receipt)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temp = path.with_suffix(path.suffix + ".tmp")
    payload = (json.dumps(dict(value), sort_keys=True) + "\n").encode("utf-8")
    descriptor = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(payload)
        stream.flush()
    temp.replace(path)


def _runner_topology(runner: Any) -> tuple[dict[str, int], bool]:
    config = getattr(runner, "config", None)
    parallel = getattr(config, "parallel_config", None)
    if config is None or parallel is None:
        raise RuntimeError("ATOM parallel topology is unavailable")
    topology = {
        "tensor_parallel_size": int(config.tensor_parallel_size),
        "pipeline_parallel_size": int(config.pipeline_parallel_size),
        "data_parallel_size": int(parallel.data_parallel_size),
        "prefill_context_parallel_size": int(config.prefill_context_parallel_size),
    }
    if topology["data_parallel_size"] != 1 or topology["prefill_context_parallel_size"] != 1:
        raise RuntimeError("B endpoint requires DP=1 and PCP=1")
    from aiter.dist.parallel_state import get_dp_group, get_pp_group, get_tp_group
    from atom.distributed.pcp_utils import get_pcp_world_size

    if int(get_tp_group().world_size) != topology["tensor_parallel_size"]:
        raise RuntimeError("runtime TP group differs from the ModelRunner config")
    if int(get_dp_group().world_size) != topology["data_parallel_size"]:
        raise RuntimeError("runtime DP group differs from the ModelRunner config")
    if int(get_pcp_world_size()) != topology["prefill_context_parallel_size"]:
        raise RuntimeError("runtime PCP group differs from the ModelRunner config")
    tp_rank = int(getattr(runner, "rank", -1))
    if tp_rank < 0 or tp_rank >= topology["tensor_parallel_size"]:
        raise RuntimeError("ModelRunner TP rank is unavailable or invalid")
    return topology, bool(get_pp_group().is_last_rank and tp_rank == 0)


def _verify_live_native_environment() -> None:
    observed = {name: os.environ.get(name) for name in NATIVE_ENV}
    if observed != NATIVE_ENV:
        raise RuntimeError(f"worker environment does not match the pinned native MXFP4 route: {observed!r}")


def install_model_runner_diagnostic(model_runner_module: Any, *, region_graph_module: Any | None = None) -> bool:
    """Install this endpoint after ATOM ModelRunner is imported; off by default."""
    config_path = os.environ.get(CONFIG_ENV)
    if not config_path:
        return False
    path = Path(config_path).resolve()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("private B schedule cannot be read") from exc
    config = validate_schedule(raw)
    _verify_live_native_environment()

    runner_cls = getattr(model_runner_module, "ModelRunner", None)
    if runner_cls is None:
        raise RuntimeError("pinned ATOM ModelRunner class is unavailable")
    if getattr(runner_cls, PATCH_MARKER, False):
        return True
    original_run_model = getattr(runner_cls, "run_model", None)
    original_postprocess = getattr(runner_cls, "postprocess", None)
    if not callable(original_run_model) or not callable(original_postprocess):
        raise RuntimeError("ATOM ModelRunner run/postprocess hooks are unavailable")
    run_parameters = list(__import__("inspect").signature(original_run_model).parameters)
    post_parameters = list(__import__("inspect").signature(original_postprocess).parameters)
    if run_parameters[:3] != ["self", "input_ids", "batch"] or post_parameters[:8] != [
        "self", "batch", "logits", "temperatures", "top_ks", "top_ps", "all_greedy", "hidden_states"
    ]:
        raise RuntimeError("pinned ATOM ModelRunner hook signature changed")

    if region_graph_module is None:
        from atom.utils import region_graph as region_graph_module
    output_root = Path(os.environ.get(B_OUTPUT_ROOT_ENV, config["scratch_root"])).resolve()
    output_dir = (output_root / config["run_id"] / "graph-receipts").resolve()
    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(output_dir, 0o700)
        except OSError:
            pass
    os.environ[GRAPH_RECEIPT_DIR_ENV] = str(output_dir)
    source_hashes = config["runtime_identity_manifest"].get("source_hashes", {})
    expected_region_graph_sha = source_hashes.get("region_graph") if isinstance(source_hashes, Mapping) else None
    if not _is_sha256(expected_region_graph_sha):
        raise RuntimeError("runtime_identity_manifest lacks the pinned region_graph SHA-256")
    install_req_graph_observer(
        region_graph_module,
        receipt_dir=output_dir,
        run_id=config["run_id"],
        serving_graph_size=64,
        expected_source_sha256=expected_region_graph_sha,
    )

    def state_for(runner: Any) -> BatchOneRunState:
        state = getattr(runner, STATE_ATTR, None)
        if state is None:
            topology, is_writer = _runner_topology(runner)
            state = BatchOneRunState(config, topology=topology, is_writer=is_writer)
            processor = getattr(runner, "tokenID_processor", None)
            state.is_deferred_out = bool(getattr(processor, "is_deferred_out", False))
            setattr(runner, STATE_ATTR, state)
        return state

    @functools.wraps(original_run_model)
    def run_model(self, input_ids, batch=None):
        if (
            _current_phase() == ACTIVE_PHASE
            and batch is not None
            and not bool(getattr(batch, "is_dummy_run", False))
        ):
            state = state_for(self)
            from atom.utils.forward_context import get_forward_context

            context = get_forward_context().context
            state.verify_inputs(input_ids, batch, context)
        return original_run_model(self, input_ids, batch)

    @functools.wraps(original_postprocess)
    def postprocess(
        self, batch, logits, temperatures, top_ks, top_ps, all_greedy,
        hidden_states, needs_independent_noise=False,
    ):
        if _current_phase() != ACTIVE_PHASE or bool(getattr(batch, "is_dummy_run", False)):
            return original_postprocess(
                self, batch, logits, temperatures, top_ks, top_ps, all_greedy,
                hidden_states, needs_independent_noise=needs_independent_noise,
            )
        state = state_for(self)
        if state.drain_pending:
            result = original_postprocess(
                self, batch, logits, temperatures, top_ks, top_ps, all_greedy,
                hidden_states, needs_independent_noise=needs_independent_noise,
            )
            state.record_sampled_output(result, final_drain=True)
            state.complete()
            return result
        forced = state.capture_and_force(
            batch, logits,
            (temperatures, top_ks, top_ps, all_greedy, hidden_states, needs_independent_noise),
        )
        result = original_postprocess(
            self, batch, forced, temperatures, top_ks, top_ps, all_greedy,
            hidden_states, needs_independent_noise=needs_independent_noise,
        )
        state.sampled_steps += 1
        state.record_sampled_output(result)
        if not state.is_deferred_out and state.sampled_steps == len(state.targets):
            state.complete()
        return result

    runner_cls.run_model = run_model
    runner_cls.postprocess = postprocess
    setattr(runner_cls, PATCH_MARKER, True)
    model_runner_module._lumen_mx_logprob_triad_b1_installed = True
    return True

