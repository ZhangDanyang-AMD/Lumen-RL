"""After-success proof of the pinned native TokenGraph/ReqGraph replay.

Wraps only the public graph record/replay boundary. Events are emitted after
the original operation returns successfully, and only for the selected B=64
request bucket. Each event includes the worker PID/replica and the recorded
segment count, so capture configuration alone cannot satisfy the gate.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
from pathlib import Path

TARGET = "atom.utils.region_graph"
PINNED_SHA256 = "fcc3110bc78b7a9ce42931833326f7de0129942f2b3c7b03fad05fc83fe67938"
_EVENTS: set[tuple] = set()
_REPLAY_COUNTS: dict[tuple, int] = {}
_WINDOW_CACHE: str | None = None
_POST_WINDOW_RECEIPTS: set[tuple] = set()


def _key_value(value):
    if isinstance(value, tuple):
        return [_key_value(v) for v in value]
    if isinstance(value, list):
        return [_key_value(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _selected(key) -> bool:
    return _key_value(key) == [64, 0]


def _read_window() -> str | None:
    marker = os.environ.get("RL2_GRAPH_WINDOW_FILE")
    if not marker:
        return None
    try:
        return Path(marker).read_text(encoding="utf-8").strip() or None
    except FileNotFoundError:
        return None


def _event(kind: str, self, key, phase, num_segments: int, *, window=None, replay_count=None) -> None:
    if not _selected(key):
        return
    if num_segments <= 0:
        raise RuntimeError(f"selected native graph {kind} has no recorded segments")
    identity = (kind, os.getpid(), os.environ.get("LUMEN_REPLICA_RANK", "unknown"),
                json.dumps(_key_value(key), separators=(",", ":")), str(phase), window)
    if identity in _EVENTS:
        return
    _EVENTS.add(identity)
    payload = {
        "event": kind,
        "pid": os.getpid(),
        "replica": os.environ.get("LUMEN_REPLICA_RANK", "unknown"),
        "rank": os.environ.get("RANK", os.environ.get("LOCAL_RANK", "unknown")),
        "key": _key_value(key),
        "phase": None if phase is None else str(phase),
        "segments": int(num_segments),
        "window": window,
        "replay_count": replay_count,
        "graph_type": type(self).__name__,
        "region_graph_sha256": PINNED_SHA256,
    }
    print("RL2_GRAPH_SUCCESS " + json.dumps(payload, sort_keys=True, separators=(",", ":")),
          file=sys.stderr, flush=True)


def _patch(module) -> None:
    source = Path(module.__file__).resolve()
    if hashlib.sha256(source.read_bytes()).hexdigest() != PINNED_SHA256:
        raise RuntimeError(f"native graph receipt source hash mismatch: {source}")
    cls = module.TokenGraph
    if getattr(cls.record, "_rl2_native_receipt", False):
        return
    original_record = cls.record
    original_replay = cls.replay

    @functools.wraps(original_record)
    def record(self, forward, args=(), kwargs=None, key=None, phase=None):
        result = original_record(self, forward, args=args, kwargs=kwargs, key=key, phase=phase)
        actual_key = self.key(args, kwargs or {}) if key is None else key
        entry = self._buckets.get((phase, actual_key))
        if entry is not None:
            _event("capture", self, actual_key, phase, entry[0].num_segments)
        return result

    @functools.wraps(original_replay)
    def replay(self, args=(), kwargs=None, key=None, phase=None):
        kwargs = kwargs or {}
        actual_key = self.key(args, kwargs) if key is None else key
        result = original_replay(self, args=args, kwargs=kwargs, key=key, phase=phase)
        if not _selected(actual_key):
            return result
        entry = self._buckets.get((phase, actual_key))
        if entry is not None:
            counter_key = (os.getpid(), os.environ.get("LUMEN_REPLICA_RANK", "unknown"),
                           json.dumps(_key_value(actual_key), separators=(",", ":")), str(phase))
            receipt_key = counter_key
            if receipt_key in _POST_WINDOW_RECEIPTS:
                return result
            count = _REPLAY_COUNTS.get(counter_key, 0) + 1
            _REPLAY_COUNTS[counter_key] = count
            # Poll the shared marker only at sparse replay counts. Once the
            # positive window is observed, cache it and emit one receipt.
            if count == 1 or count & (count - 1) == 0:
                global _WINDOW_CACHE
                if _WINDOW_CACHE is None:
                    _WINDOW_CACHE = _read_window()
                if _WINDOW_CACHE == "post_step1":
                    _event("replay", self, actual_key, phase, entry[0].num_segments,
                           window=_WINDOW_CACHE, replay_count=count)
                    _POST_WINDOW_RECEIPTS.add(receipt_key)
        return result

    record._rl2_native_receipt = True
    replay._rl2_native_receipt = True
    cls.record = record
    cls.replay = replay
    print(f"RL2_GRAPH_SUCCESS_RECEIPT_INSTALLED pid={os.getpid()} source={PINNED_SHA256}",
          file=sys.stderr, flush=True)


def install() -> None:
    from importlib.machinery import PathFinder

    if TARGET in sys.modules:
        _patch(sys.modules[TARGET])
        return

    class _Finder:
        def find_spec(self, fullname, path=None, target=None):
            if fullname != TARGET:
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
                    _patch(module)

                def __getattr__(self, name):
                    return getattr(loader, name)

            spec.loader = _Loader()
            return spec

    sys.meta_path.insert(0, _Finder())
