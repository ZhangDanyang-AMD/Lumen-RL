"""Default-off torch.profiler capture of one LumenActorWorker.update_policy call.

Enabled by ``RL2_ACTOR_PROFILE_CALL=N`` (1-based update_policy call to profile) and
``RL2_ACTOR_PROFILE_DIR``. Every rank writes an op table and wall time; ranks listed
in ``RL2_ACTOR_PROFILE_TRACE_RANKS`` (default ``0``) also write a gzipped chrome trace.
"""

from __future__ import annotations

import functools
import gzip
import json
import os
import shutil
import sys
import time
from pathlib import Path

TARGET = "lumenrl.workers.actor_worker"


def _wrap(module) -> None:
    cls = module.LumenActorWorker
    original = cls.update_policy
    if getattr(original, "_rl2_actor_profile", False):
        return
    target = int(os.environ["RL2_ACTOR_PROFILE_CALL"])
    out_dir = Path(os.environ["RL2_ACTOR_PROFILE_DIR"])
    trace_ranks = {int(r) for r in os.environ.get("RL2_ACTOR_PROFILE_TRACE_RANKS", "0").split(",") if r}

    @functools.wraps(original)
    def update_policy(self, batch):
        calls = getattr(self, "_rl2_update_calls", 0) + 1
        self._rl2_update_calls = calls
        if calls != target:
            return original(self, batch)
        import torch
        from torch.profiler import ProfilerActivity, profile

        rank = int(getattr(self, "rank", 0))
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.cuda.synchronize()
        started = time.perf_counter()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            result = original(self, batch)
            torch.cuda.synchronize()
        wall = time.perf_counter() - started
        (out_dir / f"rank{rank}-ops.txt").write_text(
            prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=80, max_name_column_width=90)
        )
        (out_dir / f"rank{rank}-wall.json").write_text(json.dumps(
            {"rank": rank, "call": calls, "profiled_update_policy_wall_s": wall,
             "rows": int(getattr(batch, "batch_size", -1))}))
        if rank in trace_ranks:
            raw = out_dir / f"rank{rank}-trace.json"
            prof.export_chrome_trace(str(raw))
            with raw.open("rb") as src, gzip.open(str(raw) + ".gz", "wb") as dst:
                shutil.copyfileobj(src, dst)
            raw.unlink()
        print(f"RL2_ACTOR_PROFILE_DONE rank={rank} call={calls} wall_s={wall:.3f}", file=sys.stderr, flush=True)
        return result

    update_policy._rl2_actor_profile = True
    cls.update_policy = update_policy


def install() -> None:
    from importlib.machinery import PathFinder

    if TARGET in sys.modules:
        _wrap(sys.modules[TARGET])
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
                    _wrap(module)

                def __getattr__(self, name):
                    return getattr(loader, name)

            spec.loader = _Loader()
            return spec

    sys.meta_path.insert(0, _Finder())
