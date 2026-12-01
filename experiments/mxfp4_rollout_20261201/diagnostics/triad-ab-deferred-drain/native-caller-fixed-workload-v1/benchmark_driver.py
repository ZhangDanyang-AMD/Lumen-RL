"""Run one server arm of a fixed, observer-off native-caller prefill screen."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib
import inspect
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from benchmark_contract import (
    ABBA_ARMS,
    TIMED_REQUEST_COUNT,
    WARMUP_COUNT,
    arm_candidate_opt_in,
    token_ids_sha256,
    validate_single_output,
    validate_cell_result,
    validate_outputs,
)


ARM_ENV = "NATIVE_MXFP4_FIXED_WORKLOAD_ARM"
BENCH_ROOT_ENV = "NATIVE_MXFP4_FIXED_WORKLOAD_ROOT"
GATE_ROOT_ENV = "NATIVE_MXFP4_MODEL_GATE_ROOT"
CANDIDATE_ROOT_ENV = "NATIVE_MXFP4_CALLER_ROOT"
EVENTS_ENV = "NATIVE_MXFP4_MODEL_GATE_EVENTS"
PHASE_ENV = "NATIVE_MXFP4_MODEL_GATE_PHASE_FILE"
OUTPUT_ENV = "NATIVE_MXFP4_MODEL_GATE_OUTPUT"
MODEL_RECEIPT_ENV = "NATIVE_MXFP4_MODEL_SOURCE_RECEIPT"
EXPECTED_IMAGE_ENV = "NATIVE_MXFP4_MODEL_GATE_IMAGE_ID"
ENABLE_ENV = "LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM"
EXPECTED_RUNTIME_ENV = {
    "LUMEN_ATOM_NATIVE_MXFP4_GRAPH": "1",
    "LUMEN_ATOM_MXFP4_2D": "1",
    "LUMEN_ATOM_RL_PATCH": "1",
    "LUMEN_ATOM_MAIN_LIFECYCLE": "1",
    "ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM": "1",
}


def _atomic_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _hash_requests(rows: list[list[int]]) -> list[str]:
    return [token_ids_sha256(row) for row in rows]


def _single_worker(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    if len(rows) != 1 or rows[0].get("rank") != 0:
        raise RuntimeError(f"{label} must contain exactly TP rank 0")
    return rows[0]


def _validate_refit_row(row: dict[str, Any], *, committed: bool, candidate: bool) -> None:
    expected_generation = 1 if committed else None
    if (
        row.get("mxfp4_2d_target_count") != 144
        or row.get("refit_installed") is not True
        or row.get("refit_generation") != expected_generation
    ):
        raise RuntimeError(f"native refit receipt mismatch: {row!r}")
    caller = row.get("native_mxfp4_caller")
    if candidate:
        if (
            not isinstance(caller, dict)
            or caller.get("enabled") is not True
            or caller.get("registered_layers") != 72
            or caller.get("generation") != (1 if committed else 0)
            or caller.get("pending_generation") is not None
            or caller.get("failed_closed") is not False
        ):
            raise RuntimeError("candidate worker receipt is incomplete or not at the expected generation")
    elif isinstance(caller, dict) and caller.get("enabled") is True:
        raise RuntimeError("plain baseline unexpectedly has an enabled native caller")


def _check_environment(arm: str, model_path: Path, output_path: Path) -> tuple[Any, dict[str, str]]:
    if arm not in ABBA_ARMS:
        raise ValueError(f"arm must be one of {ABBA_ARMS}")
    if not model_path.is_dir():
        raise RuntimeError(f"model path is not a directory: {model_path}")
    for name, expected in EXPECTED_RUNTIME_ENV.items():
        if os.environ.get(name) != expected:
            raise RuntimeError(f"required runtime opt-in {name}={expected!r} is missing")
    if os.environ.get(ENABLE_ENV) != arm_candidate_opt_in(arm):
        raise RuntimeError(f"{ENABLE_ENV} must match benchmark arm {arm}")
    gate_root = Path(os.environ[GATE_ROOT_ENV]).resolve(strict=True)
    candidate_root = Path(os.environ[CANDIDATE_ROOT_ENV]).resolve(strict=True)
    if Path(os.environ[BENCH_ROOT_ENV]).resolve(strict=True) != Path(__file__).resolve().parent:
        raise RuntimeError(f"{BENCH_ROOT_ENV} must point to this benchmark package")

    gate = importlib.import_module("model_gate_driver")
    if gate_root != Path(gate.__file__).resolve().parent:
        raise RuntimeError("model-gate module did not load from the explicitly pinned package root")
    manifest = gate.MANIFEST
    if os.environ.get(EXPECTED_IMAGE_ENV) != manifest["approved_target_image"]:
        raise RuntimeError("outer-attested image ID differs from the pinned model-gate image")
    for name, expected in manifest["required_environment"].items():
        if name == ENABLE_ENV:
            continue
        if os.environ.get(name) != expected:
            raise RuntimeError(f"required startup environment {name}={expected!r} is missing")
    if not os.environ.get(MODEL_RECEIPT_ENV):
        raise RuntimeError(f"{MODEL_RECEIPT_ENV} is required")

    from gate_contract import verify_candidate_manifest

    verify_candidate_manifest(candidate_root, manifest["candidate_manifest_sha256"])
    if output_path.exists():
        raise RuntimeError(f"refusing to overwrite benchmark output: {output_path}")
    events = Path(os.environ[EVENTS_ENV])
    phase = Path(os.environ[PHASE_ENV])
    if events.resolve() == phase.resolve() or output_path.resolve() in (events.resolve(), phase.resolve()):
        raise RuntimeError("events, phase, and output paths must be distinct")
    phase.parent.mkdir(parents=True, exist_ok=True)
    if phase.exists():
        raise RuntimeError(f"refusing to reuse phase marker: {phase}")
    if events.is_file():
        rows = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines() if line.strip()]
        parent_rows = [row for row in rows if row.get("pid") == os.getpid()]
        if len(parent_rows) != 1 or parent_rows[0].get("event") != "fixed_workload_observer_installed":
            raise RuntimeError("events file contains foreign or prior-run parent data")
        if parent_rows[0].get("arm") != arm:
            raise RuntimeError("startup observer arm differs from benchmark CLI arm")
    else:
        raise RuntimeError("startup observer did not create its shared event file")
    return gate, {"gate_root": str(gate_root), "candidate_root": str(candidate_root)}


def _read_events(gate: Any) -> list[dict[str, Any]]:
    return gate._read_events()


def _events_for_cell(events: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    worker_events = [row for row in events if row.get("event") == "fixed_workload_worker_startup"]
    graph_events = [row for row in events if row.get("event") in ("capture", "replay")]
    return worker_events, graph_events


def _make_prompts(tokenizer: Any, gate: Any) -> list[list[list[int]]]:
    result = []
    for request_index in range(WARMUP_COUNT + TIMED_REQUEST_COUNT):
        seed0 = f"Fixed workload request {request_index}, first prompt. {gate._SHORT_PROMPT}"
        seed1 = f"Fixed workload request {request_index}, second prompt. {gate._SECOND_PROMPT}"
        result.append([
            gate._exact_prompt(tokenizer, seed0, 16384),
            gate._exact_prompt(tokenizer, seed1, 16384),
        ])
    hashes = [tuple(_hash_requests(prompt_pair)) for prompt_pair in result]
    if len(set(hashes)) != len(hashes):
        raise RuntimeError("fixed workload must use distinct per-request prompts to avoid prefix-cache reuse")
    return result


async def _run_arm(arm: str, model_path: Path, output_path: Path) -> dict[str, Any]:
    gate, source_roots = _check_environment(arm, model_path, output_path)
    candidate = arm.startswith("B")
    manifest = gate.MANIFEST
    model_config_path, model_config_sha = gate._model_config(model_path)
    model_source_receipt = gate._verify_model_source_receipt(model_path, model_config_sha)
    selected_gpu_map = gate._verify_selected_gpu_map()
    runtime = gate.collect_runtime_identity()
    if runtime["outer_image_attestation"] not in (
        None,
        manifest["approved_target_image"],
        manifest["approved_target_image"].removeprefix("sha256:"),
    ):
        raise RuntimeError("outer runner supplied an image identity different from the pinned image")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    engine_config, recipe = gate._generate_final_serving_config(runtime, output_path.parent)
    from lumenrl.engine.inference.atom_ray_server import ATOMRayServer
    from transformers import AutoTokenizer
    import torch

    if int(torch.cuda.device_count()) != 1:
        raise RuntimeError("fixed workload requires exactly the approved single visible GPU")
    torch.cuda.set_device(0)
    selected_gpu = torch.cuda.get_device_properties(0)
    selected_arch = str(getattr(selected_gpu, "gcnArchName", ""))
    if not selected_arch.startswith("gfx950"):
        raise RuntimeError(f"selected benchmark GPU is not gfx950: {selected_arch}")

    phase_marker = Path(os.environ[PHASE_ENV])
    events_path = Path(os.environ[EVENTS_ENV])
    output_path = output_path.resolve()
    result: dict[str, Any] = {
        "schema": "native-caller-fixed-workload-cell-v1",
        "status": "running",
        "arm": arm,
        "candidate_enabled": candidate,
        "model_path": str(model_path),
        "model_config_path": str(model_config_path),
        "model_config_sha256": model_config_sha,
        "candidate_manifest_sha256": gate.sha256_file(Path(source_roots["candidate_root"]) / "candidate_manifest.json"),
        "runtime": runtime,
        "selected_gpu": {
            "uuid": selected_gpu_map["unique_id"],
            "pci": selected_gpu_map["pci"],
            "render_node": selected_gpu_map["render"],
            "physical_map_index": selected_gpu_map["physical_map_index"],
            "arch": selected_arch,
            "map_sha256": selected_gpu_map["sha256"],
        },
        "model_source_receipt": model_source_receipt,
        "requested_engine_config": dict(engine_config),
        "final_recipe_receipt": recipe,
        "cleanup": {"server_shutdown": False},
    }
    server = None
    started = time.perf_counter_ns()
    try:
        gate._set_phase("engine_startup")
        kwargs = dict(engine_config)
        kwargs["model"] = str(model_path)
        server = ATOMRayServer(
            model_name=str(model_path),
            engine_kwargs=kwargs,
            replica_rank=0,
            base_seed=10086,
        )
        if not await server.launch():
            raise RuntimeError("ATOMRayServer.launch returned false")
        result["startup_wall_ms"] = (time.perf_counter_ns() - started) / 1e6
        result["effective_engine_config"] = gate._effective_engine_config(server.engine)
        effective_config = result["effective_engine_config"]
        result["engine_identity"] = {
            "class": f"{type(server.engine).__module__}.{type(server.engine).__name__}",
            "runner_qualname": "atom.rollout.model_runner_ext.RLHFModelRunner",
        }
        result["effective_engine_config_requested_field_projection"] = {
            key: effective_config[key] for key in engine_config if key in effective_config
        }
        result["effective_engine_config_requested_fields_missing"] = sorted(
            key for key in engine_config if key not in effective_config
        )

        initial_rows = await server.get_refit_and_c1_receipts(expect_committed=False)
        initial_worker = _single_worker(initial_rows, "startup worker receipt")
        _validate_refit_row(initial_worker, committed=False, candidate=candidate)
        result["startup_workers"] = initial_rows

        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), local_files_only=True, trust_remote_code=False
        )
        prompts = _make_prompts(tokenizer, gate)
        result["prompt_lengths"] = [16384, 16384]
        result["request_count"] = WARMUP_COUNT + TIMED_REQUEST_COUNT

        gate._set_phase("pre_refit")
        refit_started = time.perf_counter_ns()
        server.engine.load_weights(
            gate._load_safetensors(model_path),
            bucket_size_mb=recipe["public_weight_sync_bucket_size_mb"],
            num_gpus=1,
            mode="shm",
        )
        result["public_shm_refit_wall_ms"] = (time.perf_counter_ns() - refit_started) / 1e6
        committed_rows = await server.get_refit_and_c1_receipts(expect_committed=True)
        committed_worker = _single_worker(committed_rows, "committed refit receipt")
        _validate_refit_row(committed_worker, committed=True, candidate=candidate)
        result["post_refit_workers"] = committed_rows
        result["refit_generation"] = 1
        result["prompt_hash_schedule"] = [_hash_requests(pair) for pair in prompts]

        # Prove B1 ReqGraph replay through the public single-request API after
        # the committed refit. Keep this separate from the timed M=32768 batch:
        # engine startup or the M=2 tail need not be the event that replays B1.
        b1_prompt = list(tokenizer.encode(gate._SHORT_PROMPT, add_special_tokens=False))
        if not b1_prompt:
            raise RuntimeError("local tokenizer returned an empty post-refit B1 prompt")
        b1_phase = "post_refit_public_b1"
        gate._set_phase(b1_phase)
        b1_started = time.perf_counter_ns()
        b1_started_unix_ns = time.time_ns()
        b1_output = await server.generate(
            b1_prompt,
            {"max_tokens": 2, "do_sample": False, "seed": 10086},
            request_id="native-caller-fixed-workload-post-refit-public-b1",
        )
        b1_finished_unix_ns = time.time_ns()
        b1_tokens = validate_single_output(b1_output, expected_tokens=2)
        result["public_b1_replay_request"] = {
            "phase": b1_phase,
            "wall_ms": (time.perf_counter_ns() - b1_started) / 1e6,
            "started_unix_ns": b1_started_unix_ns,
            "finished_unix_ns": b1_finished_unix_ns,
            "output_token_count": len(b1_tokens),
            "prompt_sha256": _hash_requests([b1_prompt]),
            "output_sha256": _hash_requests([b1_tokens]),
        }
        _atomic_write(output_path, result)

        request_rows = []
        sampling = {"max_tokens": 1, "do_sample": False, "seed": 10086}
        for request_index, prompts_for_request in enumerate(prompts):
            role = "warmup" if request_index == 0 else "timed"
            phase = "prefill_warmup" if role == "warmup" else f"prefill_timed_{request_index - 1}"
            gate._set_phase(phase)
            begin = time.perf_counter_ns()
            started_unix_ns = time.time_ns()
            outputs = await server.generate_batch(
                prompts_for_request,
                dict(sampling),
            )
            finished_unix_ns = time.time_ns()
            elapsed_ms = (time.perf_counter_ns() - begin) / 1e6
            token_rows = validate_outputs(outputs)
            request_rows.append({
                "role": role,
                "request_index": request_index,
                "phase": phase,
                "wall_ms": elapsed_ms,
                "started_unix_ns": started_unix_ns,
                "finished_unix_ns": finished_unix_ns,
                "prompt_sha256": _hash_requests(prompts_for_request),
                "output_token_count": [len(row) for row in token_rows],
                "output_sha256": _hash_requests(token_rows),
            })
            result["requests"] = list(request_rows)
            _atomic_write(output_path, result)

        final_rows = await server.get_refit_and_c1_receipts(expect_committed=True)
        final_worker = _single_worker(final_rows, "final worker receipt")
        _validate_refit_row(final_worker, committed=True, candidate=candidate)
        final_caller = final_worker.get("native_mxfp4_caller", {})
        if candidate:
            # This source counter is a host-wall measurement collected during
            # register_layer; source fences make it synchronous layout prep.
            # It excludes the public checkpoint refit and is not GPU event time.
            result["candidate_reported_layout_prepare_wall_us"] = final_caller.get(
                "derived_layout_prepare_wall_us_total"
            )
        recorder = final_worker.get("native_caller_fixed_workload")
        if not isinstance(recorder, dict):
            raise RuntimeError("final worker receipt lacks fixed-workload dispatch/event data")
        startup_events, graph_events = _events_for_cell(_read_events(gate))
        startup = startup_events[-1] if startup_events else {}
        if startup.get("candidate_enabled") is not candidate or startup.get("selected_layer_count") != 72:
            raise RuntimeError("worker startup event does not confirm the arm and 72 selected layers")
        result.update({
            "status": "captured_pending_validation",
            "candidate_enabled": candidate,
            "registered_layers": startup["selected_layer_names"],
            "worker_startup_event": startup,
            "worker_samples": recorder.get("samples", []),
            "worker_dispatch_receipt": recorder,
            "graph_events": graph_events,
            "final_workers": final_rows,
        })
        _atomic_write(output_path, result)
        return result
    except BaseException as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        try:
            result["worker_events"] = _read_events(gate)
            if server is not None and server.engine is not None:
                rows = await server.get_refit_and_c1_receipts(expect_committed=False)
                result["last_worker_receipts_before_cleanup"] = rows
        except BaseException as receipt_error:
            result["receipt_error"] = f"{type(receipt_error).__name__}: {receipt_error}"
        return result
    finally:
        if server is not None and server.engine is not None:
            engine = server.engine
            shutdown = getattr(engine, "shutdown", None)
            method = "shutdown"
            if not callable(shutdown):
                shutdown = getattr(engine, "close", None)
                method = "close"
            result["cleanup"]["engine_shutdown_method"] = method
            try:
                if not callable(shutdown):
                    raise RuntimeError("AsyncLLMEngine exposes neither shutdown() nor close()")
                shutdown_result = shutdown()
                if inspect.isawaitable(shutdown_result):
                    await shutdown_result
                result["cleanup"]["server_shutdown"] = True
            except BaseException as cleanup_error:
                result["status"] = "failed"
                result["cleanup"]["server_shutdown"] = False
                result["cleanup"]["error"] = f"{type(cleanup_error).__name__}: {cleanup_error}"
            finally:
                server.engine = None
        else:
            result["cleanup"]["server_shutdown"] = True
        try:
            result["worker_events"] = _read_events(gate)
        except BaseException:
            pass
        try:
            _atomic_write(output_path, result)
        except OSError:
            pass


async def _async_main(arm: str, model_path: Path, output_path: Path) -> int:
    result = await _run_arm(arm, model_path, output_path)
    if result.get("status") == "captured_pending_validation":
        try:
            if result.get("cleanup", {}).get("server_shutdown") is not True:
                raise RuntimeError("public AsyncLLMEngine did not confirm clean shutdown")
            validate_cell_result(result, expected_arm=arm, allow_pending=True)
            result["status"] = "complete"
        except BaseException as exc:
            result["status"] = "failed"
            result["error"] = f"{type(exc).__name__}: {exc}"
            result["traceback"] = traceback.format_exc()
    _atomic_write(output_path, result)
    if result.get("status") != "complete" or result.get("cleanup", {}).get("server_shutdown") is not True:
        print(f"FIXED_WORKLOAD_NO_GO {result.get('error', result.get('status'))}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps({
        "status": result["status"],
        "arm": arm,
        "candidate_enabled": result["candidate_enabled"],
        "refit_generation": result.get("refit_generation"),
        "prompt_lengths": result.get("prompt_lengths"),
        "request_count": result.get("request_count"),
        "event_count": len(result.get("worker_samples", [])),
        "graph_replay_count": sum(row.get("event") == "replay" for row in result.get("graph_events", [])),
        "performance_claim_allowed": False,
    }, sort_keys=True), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=ABBA_ARMS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    os.environ[ARM_ENV] = args.arm
    os.environ[OUTPUT_ENV] = str(output)
    result: dict[str, Any] = {
        "schema": "native-caller-fixed-workload-cell-v1",
        "status": "failed",
        "arm": args.arm,
        "candidate_enabled": args.arm.startswith("B"),
        "cleanup": {"server_shutdown": False},
    }
    try:
        status = asyncio.run(_async_main(args.arm, Path(args.model).resolve(strict=True), output))
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        try:
            _atomic_write(output, result)
        except OSError:
            pass
        print(f"FIXED_WORKLOAD_NO_GO {result['error']}", file=sys.stderr, flush=True)
        return 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
