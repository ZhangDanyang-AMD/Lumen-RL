"""Ray-colocated ATOM rollout server for LumenRL.

This mirrors the native Ray vLLM rollout path, but hosts ATOM's
``AsyncLLMEngine`` in each colocated Ray actor. The public RPC surface matches
``VLLMRayServer`` closely enough for ``VLLMHttpEngine`` to route token-in
generation and for the trainer to reuse the existing ZMQ CUDA-IPC weight sync.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import logging
import os
import queue
import socket
import sys
import threading
import time
from multiprocessing import shared_memory
from typing import Any, Optional
from uuid import uuid4

import torch
import zmq

logger = logging.getLogger(__name__)
# A Ray actor configures no logging at all, so records fall through to
# `logging.lastResort`, which drops anything below WARNING. Everything
# this module says at INFO -- including the KV pool each engine actually
# got, the number that makes `gpu_memory_utilization` comparable between
# engines -- was being thrown away. Setting the level is not enough on its
# own; the records need somewhere to go. Ray relays actor stderr to the
# driver, so a stream handler is all it takes, and the guard keeps the
# driver process (where the root logger is already configured) from
# printing everything twice.
logger.setLevel(os.getenv("LUMENRL_LOGGING_LEVEL", "INFO"))
if not logger.handlers and not logging.getLogger().handlers:
    _h = logging.StreamHandler(sys.stderr)
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_h)


class ATOMRayServer:
    """Ray actor hosting one ATOM AsyncLLMEngine on a colocated GPU."""

    def __init__(
        self,
        model_name: str,
        engine_kwargs: dict[str, Any],
        replica_rank: int,
        base_seed: Optional[int] = None,
    ) -> None:
        self.model_name = model_name
        self.engine_kwargs = dict(engine_kwargs)
        self.replica_rank = int(replica_rank)
        self.base_seed = base_seed
        self.engine = None
        # ATOM's preemption counter is cumulative; keep the last reading so
        # each batch can report its own.
        self._preemptions_seen = 0
        # Single-threaded streaming pump so multiple concurrent `generate_group`
        # calls continuously feed one continuous-batching engine without locks
        # or cross-thread mutation of `io_processor` / `core_mgr`.
        self._stream_cmd_q: queue.Queue = queue.Queue()
        self._stream_thread: Optional[threading.Thread] = None
        self._stream_lock = threading.Lock()
        self._stream_idle_evt = threading.Event()
        self._stream_idle_evt.set()
        self._stream_stop = False
        self._stream_paused = False

    async def launch(self) -> bool:
        from atom.rollout.async_engine import AsyncLLMEngine

        kwargs = dict(self.engine_kwargs)
        mxfp4_spec = kwargs.pop("lumenrl_mxfp4", None)
        if mxfp4_spec:
            from lumenrl.quantization.mxfp4_config import ROLLOUT_ENV

            # Read by the runner in ATOM's spawned engine process.
            os.environ[ROLLOUT_ENV] = mxfp4_spec
            kwargs["runner_qualname"] = "lumenrl.engine.inference.mxfp4_model_runner.MXFP4ModelRunner"
        kwargs.setdefault("model", self.model_name)
        kwargs.setdefault("master_addr", self._get_node_ip())
        kwargs.setdefault("port", self._get_free_port())
        spec_cfg = kwargs.get("speculative_config")
        env_eagle_dir = os.environ.get("LUMENRL_EAGLE3_DRAFT_MODEL", "").strip()
        env_spec_k = int(os.environ.get("LUMENRL_SUFFIX_SPEC_K", "0") or 0)
        if spec_cfg is None and env_eagle_dir:
            eagle_k = int(os.environ.get("LUMENRL_EAGLE3_K", "3") or 3)
            spec_cfg = {"method": "eagle3", "model": env_eagle_dir, "num_speculative_tokens": eagle_k}
        elif spec_cfg is None and env_spec_k > 0:
            spec_cfg = {"method": "suffix", "num_speculative_tokens": env_spec_k}
        if isinstance(spec_cfg, dict):
            from atom.config import SpeculativeConfig
            from lumenrl.engine.inference.suffix_drafter import install_suffix_drafter
            install_suffix_drafter()
            spec_d = dict(spec_cfg)
            spec_d.setdefault("model", self.model_name)
            kwargs["speculative_config"] = SpeculativeConfig(**spec_d)
        self._pin_cudagraph_mode(kwargs)
        self.engine = AsyncLLMEngine(**kwargs)
        logger.info(
            "ATOMRayServer[%d]: AsyncLLMEngine ready (master=%s:%s online_quant=%s).",
            self.replica_rank,
            kwargs.get("master_addr"),
            kwargs.get("port"),
            kwargs.get("online_quant_config"),
        )
        return True

    @staticmethod
    def _is_no_eager(kwargs: dict[str, Any]) -> bool:
        """Will this rollout run torch.compile and capture CUDA graphs?

        `_pin_cudagraph_mode` applies exactly here and nowhere else: under
        `enforce_eager` there are no graphs for a cudagraph_mode to describe.
        """
        comp_cfg = kwargs.get("compilation_config") or {}
        level = int(comp_cfg.get("level", 0) or 0)
        return level > 0 or not bool(kwargs.get("enforce_eager", True))

    def _pin_cudagraph_mode(self, kwargs: dict[str, Any]) -> None:
        """Choose ATOM's CUDA-graph strategy for a no-eager rollout.

        Only applies once torch.compile is on (``enforce_eager=false`` or
        ``compilation_config.level>0``). ATOM leaves ``cudagraph_mode`` unset and
        then defaults it to PIECEWISE, which gives every compiled dense piece its
        own graph and asserts that the piece's inputs keep their capture-time
        addresses. The attention between two pieces runs eager and allocates its
        output afresh each call, so the very first replay aborts all rollout
        workers with "Input addresses for cudagraphs are different during
        replay". FULL captures the whole forward instead and has no such
        boundary.

        Override with ``atom_cfg.engine_kwargs.compilation_config.cudagraph_mode``.
        ATOM builds that pin the mode themselves still win — this only supplies a
        value.
        """
        if not self._is_no_eager(kwargs):
            return

        comp_cfg = dict(kwargs.get("compilation_config") or {})
        level = int(comp_cfg.get("level", 0) or 0)
        mode = comp_cfg.get("cudagraph_mode") or "FULL"
        if isinstance(mode, str):
            from atom.config import CUDAGraphMode

            try:
                mode = CUDAGraphMode[mode.upper()]
            except KeyError as exc:
                supported = ", ".join(m.name for m in CUDAGraphMode)
                raise ValueError(
                    f"unknown ATOM cudagraph_mode {mode!r}; supported: {supported}"
                ) from exc

        comp_cfg["cudagraph_mode"] = mode
        kwargs["compilation_config"] = comp_cfg
        logger.info(
            "ATOMRayServer[%d]: no-eager rollout with compilation level=%d, "
            "cudagraph_mode=%s",
            self.replica_rank,
            level,
            getattr(mode, "name", mode),
        )

    @staticmethod
    def _get_node_ip() -> str:
        try:
            import ray
            return ray.util.get_node_ip_address()
        except Exception:
            return socket.gethostbyname(socket.gethostname())

    @staticmethod
    def _get_free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("", 0))
            return int(sock.getsockname()[1])

    def ready(self) -> bool:
        return self.engine is not None

    def _build_sampling_params(self, params: dict[str, Any], prompt_length: int):
        from atom.sampling_params import SamplingParams

        params = dict(params)
        max_model_len = int(self.engine_kwargs.get("max_model_len") or 0)
        max_possible = None
        if max_model_len > 0:
            max_possible = max(1, max_model_len - int(prompt_length))

        max_tokens = params.pop("max_tokens", params.pop("max_new_tokens", 128))
        if max_possible is not None:
            max_tokens = min(int(max_tokens), max_possible)

        seed = params.pop("seed", None)
        if seed is None:
            env_seed = os.getenv("ATOM_SAMPLING_SEED")
            seed = int(env_seed) if env_seed not in (None, "") else None
        if seed is None and self.base_seed is not None:
            seed = int(self.base_seed) + self.replica_rank

        # ATOM accepts bool/int for logprobs. LumenRL passes vLLM-style
        # logprobs=0 when token logprobs are requested.
        logprobs = params.pop("logprobs", None)
        if logprobs is not None:
            if isinstance(logprobs, bool):
                logprobs = logprobs
            else:
                logprobs = int(logprobs) >= 0

        if params.pop("do_sample", None) is False:
            params["temperature"] = 0.0
            params["top_k"] = -1
            params["top_p"] = 1.0

        temperature = float(params.pop("temperature", 1.0))
        top_p = float(params.pop("top_p", 1.0))
        top_k = int(params.pop("top_k", -1))
        ignore_eos = bool(params.pop("ignore_eos", False))
        stop_strings = params.pop("stop_strings", params.pop("stop", None))

        for key in ("repetition_penalty", "stop_token_ids", "min_tokens"):
            if key in params:
                logger.debug("ATOM rollout dropping unsupported sampling param %s=%r", key, params.pop(key))
        if params:
            logger.debug("ATOM rollout dropping unsupported sampling params: %s", sorted(params))

        sp_kwargs = {
            "max_tokens": max(1, int(max_tokens)),
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "logprobs": logprobs,
            "seed": seed,
            "ignore_eos": ignore_eos,
            "stop_strings": stop_strings,
        }
        fields = getattr(SamplingParams, "__dataclass_fields__", None)
        if fields:
            sp_kwargs = {k: v for k, v in sp_kwargs.items() if k in fields}
        return SamplingParams(**sp_kwargs)

    async def generate(
        self,
        prompt: list[int],
        sampling_params: dict[str, Any],
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        if self.engine is None:
            raise RuntimeError("ATOMRayServer.launch() must be called before generate().")

        prompt_ids = list(prompt)
        sp = self._build_sampling_params(sampling_params, prompt_length=len(prompt_ids))
        rid = request_id or uuid4().hex

        def _generate_blocking():
            return self.engine.generate([prompt_ids], sp, request_ids=[rid])[0]

        out = await asyncio.get_event_loop().run_in_executor(None, _generate_blocking)
        token_ids = list(out.get("token_ids", [])) if isinstance(out, dict) else []
        logprobs = out.get("logprobs") if isinstance(out, dict) else None
        return {
            "text": out.get("text", "") if isinstance(out, dict) else "",
            "prompt_token_ids": prompt_ids,
            "token_ids": token_ids,
            "logprobs": [float(x) for x in logprobs] if logprobs is not None else None,
        }

    async def generate_batch(
        self,
        prompts: list[list[int]],
        sampling_params: dict[str, Any],
    ) -> list[dict[str, Any]]:
        if self.engine is None:
            raise RuntimeError("ATOMRayServer.launch() must be called before generate_batch().")

        # When the streaming loop is active (e.g. partial rollout paused between
        # steps during validation), route through the single-owner stream worker.
        if self._stream_thread is not None and self._stream_thread.is_alive():
            was_paused = self._stream_paused
            if was_paused:
                await self.resume_generation()
            try:
                prompt_ids_list = [list(p) for p in prompts]
                grouped_prompts_s: list[list[int]] = []
                grouped_counts_s: list[int] = []
                for p_ids in prompt_ids_list:
                    if grouped_prompts_s and p_ids == grouped_prompts_s[-1]:
                        grouped_counts_s[-1] += 1
                    else:
                        grouped_prompts_s.append(p_ids)
                        grouped_counts_s.append(1)
                val_seq_cap = max(1, int(os.environ.get("LUMENRL_PARTIAL_VAL_SEQ_CAP", "192") or 192))
                active_val_seqs = 0
                val_cond = asyncio.Condition()

                async def _run_val_group(idx: int, p_ids: list[int], cnt: int) -> list[dict[str, Any]]:
                    nonlocal active_val_seqs
                    need = min(int(cnt), val_seq_cap)
                    async with val_cond:
                        while active_val_seqs > 0 and active_val_seqs + need > val_seq_cap:
                            await val_cond.wait()
                        active_val_seqs += need
                    try:
                        return await self.generate_group(
                            f"batch-{idx}-{uuid4().hex[:8]}", p_ids, cnt, sampling_params
                        )
                    finally:
                        async with val_cond:
                            active_val_seqs = max(0, active_val_seqs - need)
                            val_cond.notify_all()

                coros = [
                    _run_val_group(idx, p_ids, cnt)
                    for idx, (p_ids, cnt) in enumerate(zip(grouped_prompts_s, grouped_counts_s))
                ]
                group_outs = await asyncio.gather(*coros)
                return [item for sub in group_outs for item in sub]
            finally:
                if was_paused:
                    await self.pause_generation()

        prompt_ids_list = [list(p) for p in prompts]
        grouped_prompts: list[list[int]] = []
        grouped_counts: list[int] = []
        for prompt_ids in prompt_ids_list:
            if grouped_prompts and prompt_ids == grouped_prompts[-1]:
                grouped_counts[-1] += 1
            else:
                grouped_prompts.append(prompt_ids)
                grouped_counts.append(1)

        request_ids = [uuid4().hex for _ in grouped_prompts]
        params = []
        for prompt_ids, n in zip(grouped_prompts, grouped_counts):
            sp = self._build_sampling_params(sampling_params, prompt_length=len(prompt_ids))
            if n > 1 and hasattr(sp, "n"):
                sp.n = n
            params.append(sp)

        def _generate_blocking():
            return self.engine.generate(grouped_prompts, params, request_ids=request_ids)

        outs = await asyncio.get_event_loop().run_in_executor(None, _generate_blocking)
        self._log_kv_pressure()
        results: list[dict[str, Any]] = []
        expanded_prompts = [p for p, n in zip(grouped_prompts, grouped_counts) for _ in range(n)]
        if os.environ.get("LUMENRL_ATOM_CHECK_ALIGNMENT"):
            self._audit_alignment(expanded_prompts, outs)
        for p_ids, out in zip(expanded_prompts, outs):
            token_ids = list(out.get("token_ids", [])) if isinstance(out, dict) else []
            logprobs = out.get("logprobs") if isinstance(out, dict) else None
            results.append({
                "text": out.get("text", "") if isinstance(out, dict) else "",
                "prompt_token_ids": p_ids,
                "token_ids": token_ids,
                "logprobs": [float(x) for x in logprobs] if logprobs is not None else None,
            })
        return results

    def _ensure_stream_worker(self) -> None:
        with self._stream_lock:
            if self._stream_thread is not None and self._stream_thread.is_alive():
                return
            self._stream_stop = False
            t = threading.Thread(
                target=self._stream_worker_loop,
                name=f"atom-stream-pump-{self.replica_rank}",
                daemon=True,
            )
            t.start()
            self._stream_thread = t

    def _stream_worker_loop(self) -> None:
        groups: dict[str, dict[str, Any]] = {}
        seq_to_group: dict[int, str] = {}
        drain_waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future]] = []
        paused = False

        def _notify_drains() -> None:
            while drain_waiters:
                lp, ft = drain_waiters.pop()
                if not ft.done():
                    lp.call_soon_threadsafe(ft.set_result, True)

        def _deliver_seqs(seqs: list) -> None:
            outs = self.engine.io_processor.postprocess(seqs)
            for sid, out in outs.items():
                gid = seq_to_group.pop(sid, None)
                if gid is None:
                    continue
                g = groups.get(gid)
                if g is None:
                    continue
                g["outs"][sid] = out
                if len(g["outs"]) == len(g["seq_ids"]):
                    groups.pop(gid, None)
                    if not g["aborted"] and not g["fut"].done():
                        p_ids = g["prompt"]
                        res_list: list[dict[str, Any]] = []
                        for s_id in g["seq_ids"]:
                            o = g["outs"][s_id]
                            t_ids = list(o.get("token_ids", [])) if isinstance(o, dict) else []
                            lps = o.get("logprobs") if isinstance(o, dict) else None
                            res_list.append({
                                "text": o.get("text", "") if isinstance(o, dict) else "",
                                "prompt_token_ids": p_ids,
                                "token_ids": t_ids,
                                "logprobs": [float(x) for x in lps] if lps is not None else None,
                                "finish_reason": o.get("finish_reason", "") if isinstance(o, dict) else "",
                            })
                        g["loop"].call_soon_threadsafe(g["fut"].set_result, res_list)

        def _handle_cmd(cmd_tuple: tuple) -> None:
            nonlocal paused
            kind = cmd_tuple[0]
            if kind == "stop":
                self._stream_stop = True
                return
            if kind == "pause":
                _, lp, ft = cmd_tuple
                try:
                    if self.engine is not None and not paused:
                        self.engine.pause_generation(mode="keep")
                        paused = True
                        self._stream_paused = True
                        while not self.engine.core_mgr.outputs_queue.empty():
                            try:
                                s_batch = self.engine.core_mgr.outputs_queue.get_nowait()
                            except queue.Empty:
                                break
                            if isinstance(s_batch, BaseException):
                                raise s_batch
                            if s_batch:
                                _deliver_seqs(s_batch)
                        self._log_kv_pressure()
                    self._stream_idle_evt.set()
                    n_pend = len(self.engine.io_processor.requests) if self.engine is not None else 0
                    if not ft.done():
                        lp.call_soon_threadsafe(ft.set_result, int(n_pend))
                except Exception as exc:  # noqa: BLE001
                    if not ft.done():
                        lp.call_soon_threadsafe(ft.set_exception, exc)
                return
            if kind == "resume":
                _, lp, ft = cmd_tuple
                try:
                    if self.engine is not None and paused:
                        self.engine.resume_generation()
                        paused = False
                        self._stream_paused = False
                    if groups or (self.engine is not None and self.engine.io_processor.has_pending_requests()):
                        self._stream_idle_evt.clear()
                    if not ft.done():
                        lp.call_soon_threadsafe(ft.set_result, True)
                except Exception as exc:  # noqa: BLE001
                    if not ft.done():
                        lp.call_soon_threadsafe(ft.set_exception, exc)
                return
            if kind == "add":
                _, gid, p_ids, sp, lp, ft = cmd_tuple
                try:
                    if not self.engine.io_processor.has_pending_requests() and not paused:
                        self.engine.core_mgr.reset_dp_router()
                    fanout = self.engine.io_processor.preprocess_fanout(
                        p_ids, sp, parent_request_id=gid,
                    )
                    sids = [s.id for s in fanout]
                    groups[gid] = {
                        "prompt": p_ids,
                        "seq_ids": sids,
                        "outs": {},
                        "loop": lp,
                        "fut": ft,
                        "aborted": False,
                    }
                    for sid in sids:
                        seq_to_group[sid] = gid
                    self.engine.core_mgr.keep_finished_outputs = True
                    self.engine.core_mgr.add_request(fanout)
                except Exception as exc:  # noqa: BLE001
                    if not ft.done():
                        lp.call_soon_threadsafe(ft.set_exception, exc)
                return
            if kind == "abort_and_drain":
                _, gids_to_abort, lp, ft = cmd_tuple
                if self.engine is not None and paused:
                    try:
                        self.engine.resume_generation()
                    except Exception:  # noqa: BLE001
                        pass
                    paused = False
                    self._stream_paused = False
                    self._stream_idle_evt.clear()
                for gid in gids_to_abort:
                    g = groups.get(gid)
                    if g is None or g["aborted"]:
                        continue
                    g["aborted"] = True
                    for sid in g["seq_ids"]:
                        if sid not in g["outs"]:
                            try:
                                self.engine.core_mgr.abort_request(sid)
                            except Exception:  # noqa: BLE001
                                pass
                    if not g["fut"].done():
                        g["loop"].call_soon_threadsafe(g["fut"].set_result, [])
                drain_waiters.append((lp, ft))

        def _flush_pending_adds(add_cmds: list[tuple]) -> None:
            if not add_cmds:
                return
            if not self.engine.io_processor.has_pending_requests() and not paused:
                self.engine.core_mgr.reset_dp_router()
            all_fanout = []
            for _, gid, p_ids, sp, lp, ft in add_cmds:
                try:
                    fanout = self.engine.io_processor.preprocess_fanout(
                        p_ids, sp, parent_request_id=gid,
                    )
                    sids = [s.id for s in fanout]
                    groups[gid] = {
                        "prompt": p_ids,
                        "seq_ids": sids,
                        "outs": {},
                        "loop": lp,
                        "fut": ft,
                        "aborted": False,
                    }
                    for sid in sids:
                        seq_to_group[sid] = gid
                    all_fanout.extend(fanout)
                except Exception as exc:  # noqa: BLE001
                    if not ft.done():
                        lp.call_soon_threadsafe(ft.set_exception, exc)
            if all_fanout:
                self.engine.core_mgr.keep_finished_outputs = True
                self.engine.core_mgr.add_request(all_fanout)

        idle_aborted_since: Optional[float] = None
        while not self._stream_stop:
            has_pending = (
                self.engine is not None
                and self.engine.io_processor.has_pending_requests()
            )
            pending_adds: list[tuple] = []
            if paused or (not has_pending and not groups and self._stream_cmd_q.empty()):
                idle_aborted_since = None
                if not paused:
                    _notify_drains()
                self._stream_idle_evt.set()
                cmd = self._stream_cmd_q.get()
                if cmd[0] == "add":
                    if not paused:
                        self._stream_idle_evt.clear()
                    pending_adds.append(cmd)
                    time.sleep(0.002)
                else:
                    if cmd[0] != "pause":
                        self._stream_idle_evt.clear()
                    _handle_cmd(cmd)
                if self._stream_stop:
                    break

            while True:
                try:
                    cmd = self._stream_cmd_q.get_nowait()
                except queue.Empty:
                    break
                if cmd[0] == "add":
                    if not paused:
                        self._stream_idle_evt.clear()
                    pending_adds.append(cmd)
                else:
                    _flush_pending_adds(pending_adds)
                    pending_adds.clear()
                    _handle_cmd(cmd)
            if pending_adds:
                _flush_pending_adds(pending_adds)
                pending_adds.clear()
            if self._stream_stop:
                break
            if paused:
                continue

            if self.engine is not None and self.engine.io_processor.has_pending_requests():
                try:
                    seqs = self.engine.core_mgr.outputs_queue.get(timeout=0.015)
                    if isinstance(seqs, BaseException):
                        raise seqs
                except queue.Empty:
                    seqs = None
                if seqs:
                    idle_aborted_since = None
                    _deliver_seqs(seqs)
                elif groups and all(g["aborted"] for g in groups.values()):
                    # Safety valve: if every remaining group was aborted and an
                    # unscheduled seq was dropped before reaching the core, clear
                    # stale io_processor bookkeeping after a brief grace window.
                    now = time.monotonic()
                    if idle_aborted_since is None:
                        idle_aborted_since = now
                    elif now - idle_aborted_since > 1.0:
                        for gid in list(groups.keys()):
                            g = groups.pop(gid)
                            for sid in g["seq_ids"]:
                                seq_to_group.pop(sid, None)
                                self.engine.io_processor.requests.pop(sid, None)
                        idle_aborted_since = None

                if not self.engine.io_processor.has_pending_requests():
                    for gid in list(groups.keys()):
                        g = groups.pop(gid)
                        if not g["fut"].done():
                            g["loop"].call_soon_threadsafe(g["fut"].set_result, [])
                    seq_to_group.clear()
                    self._log_kv_pressure()
                    _notify_drains()
            else:
                if groups:
                    for gid in list(groups.keys()):
                        g = groups.pop(gid)
                        if not g["fut"].done():
                            g["loop"].call_soon_threadsafe(g["fut"].set_result, [])
                    seq_to_group.clear()
                _notify_drains()

    async def generate_group(
        self,
        group_id: str,
        prompt: list[int],
        n: int,
        sampling_params: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Non-blocking fan-out of one prompt into ``n`` completions on the shared engine loop."""
        if self.engine is None:
            raise RuntimeError("ATOMRayServer.launch() must be called before generate_group().")
        self._ensure_stream_worker()
        p_ids = list(prompt)
        sp = self._build_sampling_params(sampling_params, prompt_length=len(p_ids))
        if n > 1 and hasattr(sp, "n"):
            sp.n = int(n)
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self._stream_cmd_q.put(("add", group_id, p_ids, sp, loop, fut))
        return await fut

    async def abort_groups(self, group_ids: list[str]) -> bool:
        """Abort any in-flight sequences for ``group_ids`` and wait until the engine is idle."""
        if self.engine is None or self._stream_thread is None or not self._stream_thread.is_alive():
            return True
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self._stream_cmd_q.put(("abort_and_drain", list(group_ids), loop, fut))
        return await fut

    async def pause_generation(self) -> int:
        """Pause in-flight decoding across weight sync; returns live pending seq count."""
        if self.engine is None or self._stream_thread is None or not self._stream_thread.is_alive():
            return 0
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self._stream_cmd_q.put(("pause", loop, fut))
        return int(await fut)

    async def resume_generation(self) -> bool:
        """Resume paused in-flight decoding after weight sync (KV recomputes on new weights)."""
        if self.engine is None or self._stream_thread is None or not self._stream_thread.is_alive():
            return True
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self._stream_cmd_q.put(("resume", loop, fut))
        return await fut

    async def get_live_load(self) -> tuple[int, float]:
        """Return ``(pending_sequences, kv_cache_usage_ratio)`` without blocking the stream pump."""
        if self.engine is None:
            return (0, 0.0)
        n_seq = len(self.engine.io_processor.requests)
        kv_ratio = 0.0
        try:
            st = self.engine.get_metrics_statistics() or {}
            kv_ratio = float(st.get("kv_cache_usage_ratio") or 0.0)
        except Exception:  # noqa: BLE001
            pass
        return (int(n_seq), kv_ratio)

    def _log_kv_pressure(self) -> None:
        """Report how hard this batch leaned on the KV pool.

        `timing_s/agent_loop/num_preempted` in the trainer metrics is a vLLM
        agent-loop counter that nothing on the ATOM path ever writes, so it
        reads 0 no matter what ATOM did -- which is how thousands of preemptions
        per step went unnoticed while the rollout quality fell over. ATOM keeps
        the real number; this is the one place that asks for it.

        Preemption is recompute: the sequence gives back the KV for everything
        it has generated so far and forwards the whole context again. A pool
        that cannot hold `max_num_seqs` sequences at their real length pays that
        repeatedly, so this is also the first number to look at when generation
        is slower than it should be.
        """
        try:
            stats = self.engine.get_metrics_statistics()
        except Exception:  # noqa: BLE001 -- diagnostics must never fail a step
            logger.debug("ATOM[%d]: KV pressure stats unavailable", self.replica_rank,
                         exc_info=True)
            return
        total = stats.get("kv_blocks_total") or 0
        preempt = int(stats.get("preemptions") or 0)
        delta = preempt - self._preemptions_seen
        self._preemptions_seen = preempt
        logger.info(
            "ATOM[%d] kv: blocks=%s used=%s (%.0f%%) preemptions=+%d (total %d)",
            self.replica_rank,
            total,
            stats.get("kv_blocks_used"),
            100.0 * float(stats.get("kv_cache_usage_ratio") or 0.0),
            delta,
            preempt,
        )

    def _audit_alignment(self, expanded_prompts: list[list[int]], outs: list) -> None:
        """Check that result i really was decoded against prompt i.

        ``generate_batch`` pairs ATOM's results with its own prompt list by
        position. ATOM now echoes the prompt each sequence actually used, so
        the pairing can be verified instead of assumed.

        Off unless ``LUMENRL_ATOM_CHECK_ALIGNMENT`` is set: it indexes every
        prompt in the batch, which is 768 per replica on the MoE rollout, and
        it has never once fired. Kept because the question it answers -- "did
        the engine hand back someone else's completion?" -- is the first one
        worth asking when generations look swapped, and it is the only way to
        separate that from the KV-level cross-talk that looks identical from
        the outside.
        """
        n_out = len(outs)
        n_want = len(expanded_prompts)
        # Where each distinct prompt sits in the list we sent.
        where: dict[tuple, list[int]] = {}
        for i, p_ids in enumerate(expanded_prompts):
            where.setdefault(tuple(p_ids), []).append(i)

        bad = 0
        shifts: dict[Any, int] = {}
        examples: list[tuple] = []
        for i, (p_ids, out) in enumerate(zip(expanded_prompts, outs)):
            got = out.get("prompt_token_ids") if isinstance(out, dict) else None
            if got is None:
                logger.warning("ATOM[%d] align-audit: engine did not echo prompts.", self.replica_rank)
                return
            if list(got) == list(p_ids):
                continue
            bad += 1
            # Which slot did this response actually belong to? A constant
            # offset means outputs are shifted (something went missing); a
            # scattered spread means they came back permuted.
            homes = where.get(tuple(got))
            delta = min((h - i for h in homes), key=abs) if homes else "unsent"
            shifts[delta] = shifts.get(delta, 0) + 1
            if len(examples) < 3:
                examples.append((i, delta))
        healthy = bad == 0 and n_out == n_want
        logger.log(
            logging.INFO if healthy else logging.WARNING,
            "ATOM[%d] align-audit: returned=%d expected=%d mismatched=%d "
            "offset_histogram=%s examples(idx,offset)=%s",
            self.replica_rank, n_out, n_want, bad,
            sorted(shifts.items(), key=lambda kv: -kv[1])[:8], examples,
        )

    async def update_weights_from_ipc(
        self, use_shm: bool = False, version: int | None = None
    ) -> bool:
        if self.engine is None:
            raise RuntimeError("ATOMRayServer.launch() must be called before weight sync.")
        self._stream_idle_evt.wait(timeout=30.0)
        # Newer ATOM scopes a multi-bucket sync to one session (one sync id,
        # one failure fence, one FINISH) and refuses non-final buckets outside it.
        session = getattr(self.engine.core_mgr, "weight_sync_session", None)
        with session() if callable(session) else contextlib.nullcontext():
            if use_shm:
                self._update_weights_from_shm_sync(version)
            else:
                self._update_weights_from_ipc_sync(version)
        return True

    def _get_zmq_handle(self) -> str:
        replica_rank = os.environ.get("LUMEN_REPLICA_RANK", "0")
        job_id = os.environ.get("LUMEN_RAY_JOB_ID", "0")
        return f"ipc:///tmp/lumen-colocate-zmq-{job_id}-replica-{replica_rank}-rank-0.sock"

    def _counts_are_exact(self) -> bool:
        """Whether ATOM's per-bucket ``updated`` can be compared for equality.

        Only on a BF16 rollout. With online quantization on, a fused parameter's
        shards accumulate in a staging buffer and are requantized when the last
        one arrives, so ATOM counts one update for the group and nothing for the
        shards ahead of it -- a bucket that ends mid-group reports fewer updates
        than it holds, with nothing wrong. See assert_bucket_fully_applied.
        """
        return not (self.engine_kwargs.get("online_quant_config") or {})

    @staticmethod
    def _bucket_meta(raw_bucket_meta: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], int]:
        bucket_meta: dict[str, dict[str, Any]] = {}
        used_bytes = 0
        for name, meta in raw_bucket_meta.items():
            shape = tuple(meta["shape"])
            dtype = meta["dtype"]
            offset = int(meta["offset"])
            nbytes = int(dtype.itemsize * torch.Size(shape).numel())
            bucket_meta[name] = {
                "shape": shape,
                "dtype": str(dtype),
                "offset": offset,
                "nbytes": nbytes,
            }
            used_bytes = max(used_bytes, offset + nbytes)
        return bucket_meta, used_bytes

    def _update_weights_from_ipc_sync(self, version: int | None = None) -> None:
        from torch.multiprocessing.reductions import reduce_tensor

        from atom.rollout.weight_sync import rebuild_ipc_handle

        from lumenrl.engine.inference.atom_moe_weight_sync import (
            assert_bucket_fully_applied,
            atom_routes_fused_experts,
            fused_expert_renames,
            relayout_fused_experts,
            rename_bucket_meta,
            require_unsharded_experts,
        )
        from lumenrl.engine.inference.bucketed_weight_transfer import check_bucket_version

        ctx = zmq.Context()
        socket = ctx.socket(zmq.REP)
        socket.setsockopt(zmq.LINGER, 0)
        socket.connect(self._get_zmq_handle())

        per_gpu_buffers = None
        per_gpu_ipc_handles = None
        ipc_buffer = None
        try:
            comm_metadata = socket.recv_pyobj()
            socket.send(b"")
            ipc_buffer = rebuild_ipc_handle(comm_metadata, device_id=0)
            bucket_size = int(ipc_buffer.numel())
            num_gpus = int(self.engine_kwargs.get("tensor_parallel_size", 1) or 1) * int(
                self.engine_kwargs.get("data_parallel_size", 1) or 1
            )
            per_gpu_buffers = {
                gpu_idx: torch.empty(bucket_size, dtype=torch.uint8, device=f"cuda:{gpu_idx}")
                for gpu_idx in range(num_gpus)
            }
            per_gpu_ipc_handles = {gpu_idx: reduce_tensor(buf) for gpu_idx, buf in per_gpu_buffers.items()}
            stats = {"buckets": 0, "weights": 0, "experts": 0}

            while True:
                metadata = socket.recv_pyobj()
                check_bucket_version(metadata, version)
                raw_bucket_meta = metadata["bucket_meta"]
                is_last = bool(metadata["is_last"])
                bucket_meta, used_bytes = self._bucket_meta(raw_bucket_meta)

                # Large direct-send tensors carry their own IPC handles. Materialize
                # those into a receiver-owned staging buffer so ATOM's runner sees a
                # single stable buffer handle for the whole update cycle, just like
                # verl/ATOM's native load_weights_via_ipc. ModelRunner caches the
                # first IPC mapping until is_last; passing a different handle for
                # direct-send buckets and normal buckets makes later buckets read
                # stale bytes from the first large tensor.
                direct_tensors = {
                    name: rebuild_ipc_handle(meta["handle"], device_id=0)
                    for name, meta in raw_bucket_meta.items()
                    if meta.get("handle") is not None
                }
                if used_bytes > bucket_size:
                    # Only the first bucket may grow the staging buffers: the
                    # runner has not mapped anything yet, so it picks up the new
                    # handles. Later on it is still holding the first mapping and
                    # would read a short, stale view of a fresh allocation.
                    if stats["buckets"] > 0:
                        raise RuntimeError(
                            f"bucket needs {used_bytes} B but the staging buffer is "
                            f"{bucket_size} B and ATOM's runner has already mapped it; "
                            "the sender must size its bucket to the largest tensor "
                            "(see LumenActorWorker.update_weights_ipc_send)"
                        )
                    del per_gpu_buffers
                    del per_gpu_ipc_handles
                    bucket_size = used_bytes
                    per_gpu_buffers = {
                        gpu_idx: torch.empty(bucket_size, dtype=torch.uint8, device=f"cuda:{gpu_idx}")
                        for gpu_idx in range(num_gpus)
                    }
                    per_gpu_ipc_handles = {gpu_idx: reduce_tensor(buf) for gpu_idx, buf in per_gpu_buffers.items()}

                # transformers-5.x ships MoE experts as fused tensors under names
                # an older ATOM's updater cannot resolve, and its unquantized MoE
                # path keeps those buffers in an aiter-shuffled layout that
                # nothing re-establishes after an update. Both are handled in the
                # staging buffer, before the runner reads it -- unless the ATOM
                # in this process does it itself, in which case the trainer's
                # names go through untouched.
                renames = {} if atom_routes_fused_experts() else fused_expert_renames(
                    bucket_meta
                )
                if renames:
                    require_unsharded_experts(
                        self.engine_kwargs.get("tensor_parallel_size", 1),
                        self.engine_kwargs.get("enable_expert_parallel", False),
                    )

                for gpu_idx, dst in per_gpu_buffers.items():
                    for name, tensor in direct_tensors.items():
                        meta = raw_bucket_meta[name]
                        nbytes = meta["dtype"].itemsize * torch.Size(meta["shape"]).numel()
                        offset = int(meta["offset"])
                        dst[offset : offset + nbytes].copy_(
                            tensor.contiguous().view(-1).view(torch.uint8),
                            non_blocking=True,
                        )
                    if not direct_tensors:
                        dst[:used_bytes].copy_(ipc_buffer[:used_bytes], non_blocking=True)
                    torch.cuda.synchronize(gpu_idx)
                    # After the copy: this rewrites the staged bytes, so it must
                    # not race the fill, and each per-GPU buffer needs its own
                    # pass because the runners read them independently. The
                    # device context is for the aiter kernels behind the shuffle,
                    # which launch on the current device, not the tensor's.
                    if renames:
                        with torch.cuda.device(gpu_idx):
                            relayout_fused_experts(dst, bucket_meta, renames)
                            torch.cuda.synchronize(gpu_idx)

                responses = self.engine.core_mgr.broadcast_utility_command_sync(
                    "update_weights_ipc",
                    ipc_handle=None,
                    ipc_handles=per_gpu_ipc_handles,
                    bucket_meta=rename_bucket_meta(bucket_meta, renames),
                    is_last=is_last,
                )
                assert_bucket_fully_applied(
                    responses, bucket_meta, context="ipc", exact=self._counts_are_exact()
                )
                stats["buckets"] += 1
                stats["weights"] += len(bucket_meta)
                stats["experts"] += len(renames)
                socket.send(b"")
                if is_last:
                    break
            logger.info(
                "ATOM online weight reload: buckets=%d weights=%d fused_experts=%d",
                stats["buckets"], stats["weights"], stats["experts"],
            )
        finally:
            socket.close()
            ctx.term()
            del per_gpu_buffers
            del per_gpu_ipc_handles
            del ipc_buffer
            gc.collect()
            torch.cuda.ipc_collect()
            torch.cuda.empty_cache()

    def _update_weights_from_shm_sync(self, version: int | None = None) -> None:
        from lumenrl.engine.inference.atom_moe_weight_sync import (
            assert_bucket_fully_applied,
            atom_routes_fused_experts,
            fused_expert_renames,
        )
        from lumenrl.engine.inference.bucketed_weight_transfer import check_bucket_version

        ctx = zmq.Context()
        socket = ctx.socket(zmq.REP)
        socket.setsockopt(zmq.LINGER, 0)
        socket.connect(self._get_zmq_handle())
        shm = None
        try:
            comm_metadata = socket.recv_pyobj()
            socket.send(b"")
            shm = shared_memory.SharedMemory(name=comm_metadata["name"])
            while True:
                metadata = socket.recv_pyobj()
                check_bucket_version(metadata, version)
                bucket_meta, _used_bytes = self._bucket_meta(metadata["bucket_meta"])
                if fused_expert_renames(bucket_meta) and not atom_routes_fused_experts():
                    # An older ATOM needs the fused names rewritten and its
                    # shuffled layout re-established, which the IPC path does in
                    # a staging buffer it owns. Here the segment belongs to the
                    # sender and lives in host memory, where aiter's shuffle does
                    # not run, so there is nowhere to do the same work. Refuse
                    # rather than repeat the silent-skip bug. An ATOM that routes
                    # the fused names itself does the layout on the device, after
                    # the copy, so this transport is fine there.
                    raise RuntimeError(
                        "ATOM rollout of a fused-expert MoE model needs the CUDA-IPC "
                        "weight transport; set use_shm=false. See "
                        "lumenrl/engine/inference/atom_moe_weight_sync.py."
                    )
                responses = self.engine.core_mgr.broadcast_utility_command_sync(
                    "update_weights_shm",
                    shm_name=shm.name,
                    bucket_meta=bucket_meta,
                    is_last=bool(metadata["is_last"]),
                )
                assert_bucket_fully_applied(
                    responses, bucket_meta, context="shm", exact=self._counts_are_exact()
                )
                socket.send(b"")
                if metadata["is_last"]:
                    break
        finally:
            if shm is not None:
                shm.close()
            socket.close()
            ctx.term()

    async def sleep(self, level: int = 2) -> bool:
        if self.engine is not None and hasattr(self.engine, "sleep"):
            self.engine.sleep(level=level)
        return True

    async def wake_up(self, tags: Optional[list[str]] = None) -> bool:
        if self.engine is not None and hasattr(self.engine, "wake_up"):
            self.engine.wake_up(tags=tags or ["weights", "kv_cache"])
        return True

    async def reset_prefix_cache(self) -> bool:
        if self.engine is not None and hasattr(self.engine, "clear_kv_cache"):
            self.engine.clear_kv_cache()
        elif self.engine is not None and hasattr(self.engine, "core_mgr"):
            self.engine.core_mgr.broadcast_utility_command_sync("clear_kv_cache")
        return True

    async def wait_for_requests_to_drain(self, timeout_s: float = 60.0) -> bool:
        return True

    async def shutdown(self) -> bool:
        try:
            if self.engine is not None and hasattr(self.engine, "shutdown"):
                self.engine.shutdown()
            elif self.engine is not None and hasattr(self.engine, "close"):
                self.engine.close()
        except Exception:
            pass
        self.engine = None
        return True

    async def reload_weights_from_path(self, weight_dir: str) -> bool:
        """Reload weights from a safetensors directory (for multi-GPU TP replicas)."""
        if self.engine is None:
            raise RuntimeError("ATOMRayServer.launch() must be called before reload_weights_from_path().")

        import json

        from safetensors.torch import load_file

        from atom.rollout.weight_sync import load_weights_via_shm

        index_path = os.path.join(weight_dir, "model.safetensors.index.json")
        if os.path.exists(index_path):
            with open(index_path) as f:
                index = json.load(f)
            files = sorted(set(index["weight_map"].values()))
        else:
            files = sorted(f for f in os.listdir(weight_dir) if f.endswith(".safetensors"))

        def weight_iter():
            for fname in files:
                sd = load_file(os.path.join(weight_dir, fname))
                for name, tensor in sd.items():
                    yield name, tensor

        load_weights_via_shm(self.engine.core_mgr, weight_iter(), bucket_size_mb=2048)
        logger.info("ATOMRayServer[%d]: reloaded weights from %s", self.replica_rank, weight_dir)
        return True


class ATOMReplicaManager:
    """Driver-side controller for colocated ATOM rollout actors."""

    def __init__(
        self,
        actor_wg,
        model_name: str,
        engine_kwargs: dict[str, Any],
        *,
        max_concurrency: int = 64,
        base_seed: Optional[int] = None,
    ) -> None:
        self.actor_wg = actor_wg
        self.model_name = model_name
        self.engine_kwargs = dict(engine_kwargs)
        self.max_concurrency = int(max_concurrency)
        self.base_seed = base_seed
        self.num_replicas = actor_wg.num_workers
        self.servers: list = []

    def create(self) -> None:
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        job_id = ray.get_runtime_context().get_job_id()
        infos = self.actor_wg.execute_all_sync("get_colocation_info")
        logger.info("ATOMReplicaManager: colocation infos = %s", infos)

        atom_tp = int(self.engine_kwargs.get("tensor_parallel_size", 1) or 1)
        self.tensor_parallel_size = atom_tp
        num_workers = len(infos)
        if num_workers % atom_tp != 0:
            raise ValueError(
                f"num_workers ({num_workers}) must be divisible by "
                f"atom tensor_parallel_size ({atom_tp})"
            )
        num_replicas = max(1, num_workers // atom_tp)
        self.num_replicas = num_replicas

        true_vocab_size = self._get_true_vocab_size()
        # ATOM's no-eager compilation_config.level>0 rollout needs a live Dynamo, but the
        # FSDP2 training actors must stay on TORCHDYNAMO_DISABLE=1. Scope the opt-in to the
        # rollout actors here instead of letting the launcher export it process-tree wide.
        dynamo_required = self._torch_compile_enabled()
        remote_cls = ray.remote(ATOMRayServer)

        for r in range(num_replicas):
            group = infos[r * atom_tp : (r + 1) * atom_tp]
            node_id = group[0]["node_id"]
            all_gpu_ids: list[str] = []
            for info in group:
                all_gpu_ids.extend(str(g) for g in info["gpu_ids"])
            gpu_ids_str = ",".join(all_gpu_ids)

            nccl_port = 29500 + r
            is_mxfp4_rollout = bool(self.engine_kwargs.get("lumenrl_mxfp4"))
            default_disable_ca = "0" if is_mxfp4_rollout else ("1" if atom_tp > 1 else "0")
            disable_custom_ar = os.environ.get("LUMENRL_DISABLE_CUSTOM_AR", default_disable_ca)
            env_vars = {
                "CUDA_VISIBLE_DEVICES": gpu_ids_str,
                "HIP_VISIBLE_DEVICES": gpu_ids_str,
                "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
                "RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES": "1",
                "RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES": "1",
                "NCCL_CUMEM_ENABLE": "0",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "MASTER_PORT": str(nccl_port),
                "LUMENRL_DISABLE_CUSTOM_AR": disable_custom_ar,
                **({"ATOM_USE_CUSTOM_ALL_GATHER": "0"} if disable_custom_ar in ("1", "true", "True") else {}),
                "LUMEN_REPLICA_RANK": str(r),
                "LUMEN_RAY_JOB_ID": str(job_id),
            }
            if is_mxfp4_rollout:
                env_vars["PYTORCH_CUDA_ALLOC_CONF"] = ""
                env_vars["PYTORCH_HIP_ALLOC_CONF"] = ""
            if true_vocab_size is not None:
                env_vars["LUMENRL_ATOM_TRUE_VOCAB_SIZE"] = str(true_vocab_size)
            if dynamo_required:
                env_vars["TORCHDYNAMO_DISABLE"] = "0"
            for key in (
                "LUMENRL_ATOM_CHECK_ALIGNMENT",
                "LUMENRL_EAGLE3_DRAFT_MODEL",
                "LUMENRL_EAGLE3_K",
                "LUMENRL_EAGLE3_LOSSLESS",
                "LUMENRL_SUFFIX_SPEC_K",
                "LUMENRL_SUFFIX_GATE_BS",
                "ATOM_ISOLATE_TORCH_COMPILE_CACHE",
                "ATOM_LOG_LEVEL",
                "ATOM_USE_TORCH_RMSNORM",
                "ATOM_FORCE_ATTN_TRITON",
                "VERL_ATOM_AGENT_LOG",
                "VERL_MEMORY_AGENT_LOG",
            ):
                if key in os.environ:
                    env_vars[key] = os.environ[key]
            if "ATOM_TORCH_COMPILE_CACHE_ROOT" in os.environ:
                spec_tag = os.environ.get("LUMENRL_EAGLE3_K") or os.environ.get("LUMENRL_SUFFIX_SPEC_K") or "0"
                env_vars["ATOM_TORCH_COMPILE_CACHE_ROOT"] = os.path.join(
                    os.environ["ATOM_TORCH_COMPILE_CACHE_ROOT"],
                    f"tp{atom_tp}_spec{spec_tag}",
                )

            engine_kwargs = self._engine_kwargs_for_replica(r, job_id)
            if true_vocab_size is not None:
                # Belt and braces across two ATOM generations. The pinned build
                # reads LUMENRL_ATOM_TRUE_VOCAB_SIZE from the environment above;
                # newer ones take Config.true_vocab_size and no longer look at
                # the env var. ATOM filters engine kwargs against the Config
                # dataclass fields and drops the rest, so the build that does not
                # know the field ignores this line rather than failing on it --
                # and the mask cannot go quiet just because the pin moved.
                engine_kwargs.setdefault("true_vocab_size", int(true_vocab_size))
            if disable_custom_ar in ("1", "true", "True"):
                engine_kwargs.setdefault(
                    "runner_qualname",
                    "lumenrl.engine.inference.model_runner_nocustomar.NoCustomARModelRunner",
                )

            _dbg = os.environ.get("LUMENRL_DEBUG", "0") in ("1", "true", "True")
            if _dbg:
                logger.info(
                    "[DBG] ATOMReplicaManager: replica %d — gpus=%s disable_ca=%s runner=%s",
                    r, gpu_ids_str, disable_custom_ar, engine_kwargs.get("runner_qualname", "default"),
                )

            server = remote_cls.options(
                num_gpus=0,
                num_cpus=1,
                name=f"lumen-atom-replica-{r}",
                max_concurrency=self.max_concurrency,
                scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False),
                runtime_env={"env_vars": env_vars},
            ).remote(
                model_name=self.model_name,
                engine_kwargs=engine_kwargs,
                replica_rank=r,
                base_seed=self.base_seed,
            )
            self.servers.append(server)

        logger.info(
            "ATOMReplicaManager: rollout-scoped TORCHDYNAMO_DISABLE=%s (driver keeps %s)",
            "0" if dynamo_required else "<inherited>",
            os.environ.get("TORCHDYNAMO_DISABLE", "<unset>"),
        )
        logger.info(
            "ATOMReplicaManager: launching %d replicas concurrently...",
            num_replicas,
        )
        ray.get([s.launch.remote() for s in self.servers])
        logger.info(
            "ATOMReplicaManager: launched %d colocated rollout replicas (atom_tp=%d, workers=%d).",
            num_replicas, atom_tp, num_workers,
        )

    def _torch_compile_enabled(self) -> bool:
        """True when the ATOM engine will run torch.compile (no-eager or level>0)."""
        comp_cfg = self.engine_kwargs.get("compilation_config") or {}
        level = int(comp_cfg.get("level", 0) or 0)
        return level > 0 or not bool(self.engine_kwargs.get("enforce_eager", True))

    def _get_true_vocab_size(self) -> Optional[int]:
        try:
            from transformers import AutoTokenizer

            vocab_size = len(AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True))
            logger.info("ATOMReplicaManager: true tokenizer vocab size = %d", vocab_size)
            return int(vocab_size)
        except Exception as exc:
            logger.warning("ATOMReplicaManager: failed to resolve tokenizer vocab size: %s", exc)
            return None

    def _engine_kwargs_for_replica(self, replica_rank: int, job_id: str) -> dict[str, Any]:
        kwargs = dict(self.engine_kwargs)
        if os.getenv("ATOM_ISOLATE_TORCH_COMPILE_CACHE", "0") not in {"1", "true", "TRUE", "yes", "YES"}:
            return kwargs

        if not self._torch_compile_enabled():
            return kwargs

        comp_cfg = dict(kwargs.get("compilation_config") or {})
        cache_root = os.getenv("ATOM_TORCH_COMPILE_CACHE_ROOT", "/tmp/atom_torch_compile_cache")
        safe_job_id = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(job_id))
        spec_tag = os.getenv("LUMENRL_EAGLE3_K") or os.getenv("LUMENRL_SUFFIX_SPEC_K") or "0"
        tp_sz = getattr(self, "tensor_parallel_size", int(kwargs.get("tensor_parallel_size", 1) or 1))
        comp_cfg["cache_dir"] = os.path.join(cache_root, safe_job_id, f"tp{tp_sz}_spec{spec_tag}", f"replica_{replica_rank}")
        kwargs["compilation_config"] = comp_cfg
        logger.info(
            "ATOMReplicaManager: replica %d torch compile cache_dir=%s",
            replica_rank,
            comp_cfg["cache_dir"],
        )
        return kwargs

    def sleep_all(self, level: int = 2) -> None:
        import ray
        ray.get([s.sleep.remote(level) for s in self.servers])

    def wake_all(self, tags: Optional[list[str]] = None) -> None:
        import ray
        ray.get([s.wake_up.remote(tags) for s in self.servers])

    def drain_all(self) -> None:
        import ray
        ray.get([s.wait_for_requests_to_drain.remote() for s in self.servers])

    def pause_all(self) -> list[int]:
        import ray
        return [int(x) for x in ray.get([s.pause_generation.remote() for s in self.servers])]

    def resume_all(self) -> None:
        import ray
        ray.get([s.resume_generation.remote() for s in self.servers])

    def live_loads(self) -> list[tuple[int, float]]:
        import ray
        return list(ray.get([s.get_live_load.remote() for s in self.servers]))

    def reload_weights_from_path(self, weight_dir: str) -> None:
        import ray
        ray.get([s.reload_weights_from_path.remote(weight_dir) for s in self.servers])

    def shutdown(self) -> None:
        import ray
        try:
            ray.get([s.shutdown.remote() for s in self.servers])
        except Exception:
            pass
        for s in self.servers:
            try:
                ray.kill(s)
            except Exception:
                pass
        self.servers = []
