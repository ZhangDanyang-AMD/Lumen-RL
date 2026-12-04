"""Generate/check an isolated one-step plan and monitor its event contract.
Never launches a model or training command. Only a reviewed entry can enforce the
pre-optimizer barrier; absent source-bound capability evidence is NOT_READY.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path, PurePosixPath

GIB = 1024**3
REQUIRED_CAPABILITIES = {
    "loss_and_lp_finite",
    "all_rank_preclip_grad_gate",
    "exactly_one_optimizer_step",
    "optimizer_state_finite",
    "sync_and_wake_ack",
    "no_checkpoint_writes",
    "heartbeat_and_progress",
    "stop_on_first_failure",
    "postclip_all_rank_commit_gate",
    "actor_process_group_verified",
    "live_process_counter_receipts",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def require(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def validate_budget(evidence: int, temporary: int, maximum: int) -> None:
    require(0 < maximum <= GIB, "run byte ceiling must be explicit and <=1GiB")
    require(evidence >= 0 and temporary > 0, "temporary I/O bound is mandatory")
    require(
        evidence + temporary <= maximum,
        "estimated evidence plus temporary I/O exceeds run bound",
    )


def validate_recipe(recipe: dict, parent: dict) -> None:
    require(recipe["num_training_steps"] == 1, "not a one-step recipe")
    require(recipe["checkpointing"]["resume"] is False, "resume must be false")
    require(
        recipe["checkpointing"]["save_steps"] == 10,
        "save_steps must remain10; zero means every step",
    )
    require(
        recipe["val_steps"] == 5 and recipe["eval"]["num_generations"] == 1,
        "validation cadence/mean@1 changed",
    )
    require(recipe["algorithm"]["dapo"]["num_generations"] == 8, "training n changed")
    restored = json.loads(json.dumps(recipe))
    restored["num_training_steps"] = parent["num_training_steps"]
    restored["logger"]["wandb"]["name"] = parent["logger"]["wandb"]["name"]
    restored["checkpointing"]["checkpoint_dir"] = parent["checkpointing"][
        "checkpoint_dir"
    ]
    require(
        restored == parent,
        "scientific recipe differs outside the three approved fields",
    )


def validate_worker_receipts(
    rows: list, expected_env: dict, expected_sources: dict, gpu_plan: dict
) -> None:
    expected_roles = {
        (role, rank) for role in ("training", "atom") for rank in range(4)
    }
    require(
        {(r["role"], r["rank"]) for r in rows} == expected_roles and len(rows) == 8,
        "missing/duplicate live worker identity",
    )
    require(
        len({r["job_id"] for r in rows}) == 1, "workers belong to different Ray jobs"
    )
    for r in rows:
        require(
            all(r["env"].get(k) == v for k, v in expected_env.items()),
            "worker job/actor environment differs",
        )
        require(
            r["bdf"].lower() == gpu_plan[str(4 + r["rank"])].lower(),
            "wrong GPU/PCI placement",
        )
        for name, value in expected_sources[r["role"]].items():
            s = r["sources"].get(name, {})
            require(
                s.get("sha256") == value and s.get("import_verified") is True,
                "worker actual module import/source unverified",
            )
        require(
            r.get("spawn_env_and_source_verified") is True,
            "spawn identity is unverified",
        )


def inspect_gpu_plan(expected: dict, command: str = "rocm-smi") -> dict:
    # Read-only management query, not torch/GPU computation. Unknown schema fails.
    raw = subprocess.check_output([command, "--showbus", "--json"], text=True)
    inventory = json.loads(raw)
    observed = {}
    for index, bdf in expected.items():
        card = inventory.get("card" + index, {})
        values = [
            v for k, v in card.items() if "pci" in k.lower() and "bus" in k.lower()
        ]
        require(
            len(values) == 1 and str(values[0]).lower() == bdf.lower(),
            "GPU ordinal/PCI mapping differs or unavailable",
        )
        observed[index] = values[0]
    targets = []
    for bdf in expected.values():
        m = re.fullmatch(
            r"([0-9a-fA-F]{4}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])", bdf
        )
        require(m is not None, "invalid planned BDF")
        domain, bus, dev, fn = (int(x, 16) for x in m.groups())
        found = []
        for node in Path("/sys/class/kfd/kfd/topology/nodes").iterdir():
            p = dict(
                s.split(maxsplit=1)
                for s in (node / "properties").read_text().splitlines()
                if len(s.split(maxsplit=1)) == 2
            )
            if p.get("domain") == str(domain) and p.get("location_id") == str(
                (bus << 8) | (dev << 3) | fn
            ):
                found.append(int((node / "gpu_id").read_text()))
        require(len(found) == 1 and found[0] > 0, "KFD topology ambiguous")
        targets += found
    clients = []
    for item in Path("/sys/class/kfd/kfd/proc").iterdir():
        if not item.name.isdigit():
            continue
        values = {p.name: int(p.read_text()) for p in item.glob("vram_*")}
        queues = [int((q / "gpuid").read_text()) for q in (item / "queues").iterdir()]
        require(bool(values), "KFD VRAM metadata missing")
        for target in targets:
            require(
                "vram_" + str(target) in values, "selected KFD VRAM metadata unreadable"
            )
            require(
                values["vram_" + str(target)] == 0 and target not in queues,
                "planned GPU is occupied",
            )
        clients.append({"pid": int(item.name), "vram": values, "queues": queues})
    return {"ordinal_to_bdf": observed, "kfd_gpu_ids": targets, "clients": clients}


CONTAINER_CHECK = """
import hashlib,json,os,pathlib,sys,yaml
p=json.load(sys.stdin)
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for c in iter(lambda:f.read(4194304),b''):h.update(c)
 return h.hexdigest()
for path,want in p['files'].items():
 if sha(path)!=want:raise ValueError('source/data/config SHA differs: '+path)
for k,v in p['environment'].items():
 if os.environ.get(k)!=v:raise ValueError('container preflight env differs: '+k)
if sha(p['recipe'])!=p['recipe_sha256']:raise ValueError('container recipe SHA differs')
print(json.dumps({'files_verified':p['files'],'environment':{k:os.environ[k] for k in p['environment']},'recipe':yaml.safe_load(open(p['recipe'])),'parent':yaml.safe_load(open(p['parent'])),'scope':'container CPU filesystem/environment, not live Ray workers'}))
"""


def derive(args) -> dict:
    """Offline-only derivative; never edits a prepared recipe or starts a process."""
    import yaml

    prepared = Path(args.prepared)
    parent = Path(args.parent)
    output = Path(args.output)
    require(digest(prepared) == args.prepared_sha256, "prepared recipe SHA differs")
    require(digest(parent) == args.parent_sha256, "parent recipe SHA differs")
    require(not output.exists(), "derived recipe already exists")
    before = yaml.safe_load(prepared.read_text())
    parent_data = yaml.safe_load(parent.read_text())
    validate_recipe(before, parent_data)
    candidate = json.loads(json.dumps(before))
    candidate["checkpointing"]["checkpoint_dir"] = str(
        PurePosixPath(args.run_root) / "checkpoints"
    )
    candidate["logger"]["wandb"]["name"] = args.run_name
    validate_recipe(candidate, parent_data)
    output.write_text(yaml.safe_dump(candidate, sort_keys=False))
    record = {
        "status": "OFFLINE_DERIVED_NOT_APPROVED",
        "prepared_sha256": args.prepared_sha256,
        "parent_sha256": args.parent_sha256,
        "recipe_sha256": digest(output),
        "changes": {
            "checkpointing.checkpoint_dir": {
                "before": before["checkpointing"]["checkpoint_dir"],
                "after": candidate["checkpointing"]["checkpoint_dir"],
            },
            "logger.wandb.name": {
                "before": before["logger"]["wandb"]["name"],
                "after": args.run_name,
            },
        },
        "training_started": False,
        "source_entry_barrier_verified": False,
    }
    output.with_suffix(".manifest.json").write_text(json.dumps(record, indent=2))
    if args.lock_template or args.lock_output:
        require(
            bool(args.lock_template and args.lock_output),
            "both lock-template and lock-output are required",
        )
        target = Path(args.lock_output)
        require(not target.exists(), "derived lock already exists")
        lock = json.loads(Path(args.lock_template).read_text())
        require(
            lock.get("approved_entry_proof_sha256") is None,
            "offline derivation cannot carry an entry approval",
        )
        lock.update(
            recipe_sha256=record["recipe_sha256"],
            expected_run_root=args.run_root,
            recipe_derivation_sha256=digest(output.with_suffix(".manifest.json")),
            status="NOT_READY_ENTRY_BARRIER_UNVERIFIED",
        )
        target.write_text(json.dumps(lock, indent=2))
        record["derived_lock_sha256"] = digest(target)
    return record


def entry_admission(
    lock: dict, proof_path: str | None
) -> tuple[list[str], dict | None]:
    approved = lock.get("approved_entry_proof_sha256")
    if not approved or not proof_path:
        return [
            "no independently Lead-bound entry proof for the real pre/postclip all-rank commit barrier"
        ], None
    require(
        digest(Path(proof_path)) == approved,
        "entry proof differs from separately approved lock hash",
    )
    entry = json.loads(Path(proof_path).read_text())
    require(
        REQUIRED_CAPABILITIES <= set(entry.get("capabilities", [])),
        "entry lacks active safety gates",
    )
    require(
        digest(Path(entry["source_path"])) == entry["source_sha256"],
        "reviewed entry source changed",
    )
    require(
        entry.get("model_step_limit") == 1 and entry.get("checkpoint_writes") is False,
        "entry step/checkpoint contract differs",
    )
    return [], entry


def preflight(args) -> dict:
    require(
        digest(Path(args.lock)) == args.lock_sha256,
        "lock differs from the independently supplied approved hash",
    )
    lock = json.loads(Path(args.lock).read_text())
    require(
        lock["arm"] == "mxfp4" and lock["world_size"] == 4,
        "only approved MX DP4 plan is supported",
    )
    require(
        lock.get("expected_run_root") == args.run_root,
        "run root differs from offline-derived recipe lock",
    )
    require(
        set(lock["gpu_plan"]) == {"4", "5", "6", "7"},
        "wrong GPU plan; do not use old0-3",
    )
    validate_budget(
        args.estimated_evidence_bytes, args.max_temporary_bytes, args.max_run_bytes
    )
    for x in (
        args.total_timeout,
        args.phase_timeout,
        args.heartbeat_timeout,
        args.grace_timeout,
    ):
        require(x > 0, "all timeout/grace limits must be explicit and positive")
    require(
        digest(Path(args.recipe)) == lock["recipe_sha256"], "one-step YAML SHA differs"
    )
    roots = [Path(args.run_root), Path(args.ray_root)]
    for root in roots:
        require(
            root.is_absolute() and str(root).startswith("/dev/shm/"),
            "new roots must be explicit tmpfs paths",
        )
        require(
            not root.exists() and not root.is_symlink(),
            "new root already exists; do not overwrite evidence",
        )
        require(root.parent.resolve() == root.parent, "parent symlink is not admitted")
        require(
            shutil.disk_usage(root.parent).free >= 6 * GIB, "less than6GiB headroom"
        )
    require(
        roots[0] != roots[1]
        and roots[0] not in roots[1].parents
        and roots[1] not in roots[0].parents,
        "roots overlap",
    )
    socket = (
        str(roots[1])
        + "/session_YYYY-MM-DD_HH-MM-SS_999999_9999999999/sockets/plasma_store"
    )
    require(len(os.fsencode(socket)) <= 107, "Ray socket path exceeds UNIX limit")
    environment = dict(lock["environment"])
    environment.update(
        {
            "HIP_VISIBLE_DEVICES": "4,5,6,7",
            "CUDA_VISIBLE_DEVICES": "4,5,6,7",
            "TMPDIR": str(roots[0] / "tmp"),
            "TRITON_CACHE_DIR": str(roots[0] / "triton"),
            "TORCH_EXTENSIONS_DIR": str(roots[0] / "extensions"),
        }
    )
    command = ["docker", "exec", "-i"]
    for k, v in environment.items():
        command += ["-e", k + "=" + v]
    # The payload is data; the static checker never imports model/Ray/torch.
    payload = {
        "files": lock["files"],
        "environment": environment,
        "recipe": args.recipe,
        "recipe_sha256": lock["recipe_sha256"],
        "parent": lock["parent_recipe"],
    }
    code = (
        "import io,sys; payload=sys.stdin.read(); sys.stdin=io.StringIO(payload);\n"
        + CONTAINER_CHECK
    )
    command += [args.container, "python3", "-c", code]
    result = json.loads(
        subprocess.check_output(command, input=json.dumps(payload), text=True)
    )
    validate_recipe(result["recipe"], result["parent"])
    require(
        result["recipe"]["checkpointing"]["checkpoint_dir"]
        == str(roots[0] / "checkpoints"),
        "checkpoint path escapes the monitored new run root",
    )
    gpu = inspect_gpu_plan(lock["gpu_plan"], args.rocm_smi)
    reasons, entry = entry_admission(lock, args.entry_proof)
    if not args.task10_proof:
        reasons.append("task10 proof must be bound before one-step execution")
    else:
        require(
            digest(Path(args.task10_proof)) == args.task10_sha256,
            "task10 proof SHA differs",
        )
    report = {
        "status": "NOT_READY" if reasons else "PREFLIGHT_PASS_FOR_LEAD_REVIEW",
        "training_started": False,
        "training_authorized": False,
        "not_ready_reasons": reasons,
        "lock_sha256": digest(Path(args.lock)),
        "recipe_sha256": lock["recipe_sha256"],
        "environment": environment,
        "gpu_snapshot": gpu,
        "container_check": result,
        "run_root": str(roots[0]),
        "ray_root": str(roots[1]),
        "limits": {
            "max_run_bytes": args.max_run_bytes,
            "max_temporary_bytes": args.max_temporary_bytes,
            "total_timeout_s": args.total_timeout,
            "phase_timeout_s": args.phase_timeout,
            "heartbeat_timeout_s": args.heartbeat_timeout,
            "grace_timeout_s": args.grace_timeout,
        },
        "live_GPU_worker_receipts": "still required by reviewed entry before model/update",
        "entry_proof": entry,
    }
    if args.reserve_roots:
        require(not reasons, "NOT_READY cannot reserve execution roots")
        for root in roots:
            root.mkdir(mode=0o700)
            require(root.stat().st_uid == os.getuid(), "new root owner differs")
        for name in ("tmp", "triton", "extensions", "logs"):
            (roots[0] / name).mkdir(mode=0o700)
        (roots[0] / "preflight-start-marker.json").write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "uid": os.getuid(),
                    "training_started": False,
                    "lock_sha256": report["lock_sha256"],
                },
                indent=2,
            )
        )
        (roots[0] / "preflight-result.json").write_text(json.dumps(report, indent=2))
    return report


class EventGate:
    """Fail-closed event consumer; it does not substitute for entry-side barriers."""

    def __init__(self, run_id: str):
        self.run_id = run_id
        self.ready = set()
        self.committed = set()
        self.synced = False
        self.complete = False
        self.last_sequence = {}

    def feed(self, e: dict) -> None:
        require(e.get("run_id") == self.run_id, "wrong run event")
        rank = e.get("rank", -1)
        seq = e["sequence"]
        require(seq > self.last_sequence.get(rank, -1), "duplicate/out-of-order event")
        self.last_sequence[rank] = seq
        require(e.get("global_step") == 1, "unexpected training step")
        require(
            e.get("event") not in ("actor_died", "error", "checkpoint_write"),
            "fatal event",
        )
        require(
            e.get("event")
            in (
                "heartbeat",
                "phase_enter",
                "phase_exit",
                "microbatch_progress",
                "pre_optimizer_ready",
                "optimizer_done",
                "ipc_sync",
                "wake",
                "completed",
            ),
            "unknown event cannot count as progress",
        )
        require(e.get("ok", True) is True, "stage failed")
        for value in e.get("scalars", {}).values():
            require(
                type(value) in (int, float) and math.isfinite(value),
                "nonfinite or non-numeric scalar",
            )
        event = e["event"]
        if event == "pre_optimizer_ready":
            require(rank in range(4), "invalid rank")
            required = {
                "loss",
                "raw_lp",
                "entropy",
                "is_ratio",
                "preclip_grad_norm",
                "postclip_grad_norm",
            }
            require(
                required <= set(e.get("scalars", {})), "required numeric check missing"
            )
            require(
                e.get("all_trainable_grads_finite") is True
                and e.get("unexpected_missing_grads") == 0,
                "gradient gate failed",
            )
            require(
                e.get("global_precommit_min") == 1
                and e.get("process_group_verified") is True,
                "actual all-rank precommit gate missing",
            )
            require(e.get("optimizer_step_count") == 0, "optimizer already advanced")
            self.ready.add(rank)
        elif event == "optimizer_done":
            require(
                self.ready == set(range(4)),
                "optimizer committed before all-rank finite gate",
            )
            require(
                rank in range(4)
                and rank not in self.committed
                and e.get("optimizer_step_count") == 1,
                "duplicate/invalid optimizer update",
            )
            require(
                e.get("parameters_finite") is True
                and e.get("optimizer_state_finite") is True,
                "post-update nonfinite state",
            )
            self.committed.add(rank)
        elif event in ("ipc_sync", "wake"):
            require(
                e.get("all_receivers_ack") is True,
                "IPC/wake missing receiver acknowledgement",
            )
            if event == "ipc_sync":
                require(
                    self.committed == set(range(4))
                    and e.get("source_digest_match") is True,
                    "sync before valid update or wrong weights",
                )
                self.synced = True
        elif event == "completed":
            require(
                self.committed == set(range(4)) and self.synced,
                "completion before update/sync gates",
            )
            self.complete = True


def monitor(args) -> dict:
    gate = EventGate(args.run_id)
    started = time.monotonic()
    last_progress = started
    last_seen = started
    offset = 0
    while not gate.complete:
        now = time.monotonic()
        require(now - started <= args.total_timeout, "total deadline exceeded")
        require(
            now - last_progress <= args.phase_timeout, "real progress deadline exceeded"
        )
        require(
            now - last_seen <= args.heartbeat_timeout, "heartbeat deadline exceeded"
        )
        require(
            sum(
                p.stat().st_size
                for root in (Path(args.run_root), Path(args.ray_root))
                for p in root.rglob("*")
                if p.is_file() and not p.is_symlink()
            )
            <= args.max_run_bytes,
            "I/O budget exceeded",
        )
        checkpoint_dir = Path(args.run_root) / "checkpoints"
        require(
            not checkpoint_dir.exists()
            or not any(p.is_file() for p in checkpoint_dir.rglob("*")),
            "checkpoint write detected",
        )
        p = Path(args.events)
        if p.exists():
            with p.open() as stream:
                stream.seek(offset)
                while True:
                    line = stream.readline()
                    if not line or not line.endswith("\n"):
                        break
                    e = json.loads(line)
                    gate.feed(e)
                    offset = stream.tell()
                    last_seen = time.monotonic()
                    if e["event"] != "heartbeat":
                        last_progress = last_seen
        time.sleep(0.2)
    return {
        "status": "EVENT_STREAM_CONSISTENT_UNVERIFIED",
        "training_started_by_this_tool": False,
        "training_passed": False,
        "authorizes_optimizer": False,
        "evidence_level": "external event stream only; fields can be forged and do not prove live gradients or commits",
        "claimed_committed_ranks": sorted(gate.committed),
        "required_independent_evidence": "reviewed in-process barrier plus actual current-process counters, source/PID/start-time binding and receiver/parameter cross-checks",
    }


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    der = sub.add_parser("derive")
    for name in (
        "prepared",
        "prepared-sha256",
        "parent",
        "parent-sha256",
        "output",
        "run-root",
        "run-name",
    ):
        der.add_argument("--" + name, required=True)
    der.add_argument("--lock-template")
    der.add_argument("--lock-output")
    pre = sub.add_parser("preflight")
    pre.add_argument("--lock", required=True)
    pre.add_argument("--lock-sha256", required=True)
    pre.add_argument("--recipe", required=True)
    pre.add_argument("--container", required=True)
    pre.add_argument("--rocm-smi", default="rocm-smi")
    pre.add_argument("--entry-proof")
    pre.add_argument("--task10-proof")
    pre.add_argument("--task10-sha256")
    pre.add_argument("--reserve-roots", action="store_true")
    mon = sub.add_parser("monitor")
    mon.add_argument("--run-id", required=True)
    mon.add_argument("--events", required=True)
    for p in (pre, mon):
        p.add_argument("--run-root", required=True)
        p.add_argument("--ray-root", required=True)
        p.add_argument("--max-run-bytes", type=int, required=True)
        p.add_argument("--total-timeout", type=float, required=True)
        p.add_argument("--phase-timeout", type=float, required=True)
        p.add_argument("--heartbeat-timeout", type=float, required=True)
    pre.add_argument("--estimated-evidence-bytes", type=int, required=True)
    pre.add_argument("--max-temporary-bytes", type=int, required=True)
    pre.add_argument("--grace-timeout", type=float, required=True)
    args = parser.parse_args()
    try:
        result = (
            derive(args)
            if args.mode == "derive"
            else (preflight(args) if args.mode == "preflight" else monitor(args))
        )
        print(json.dumps(result, indent=2))
        raise SystemExit(2 if result["status"] == "NOT_READY" else 0)
    except Exception as exc:  # noqa: BLE001 -- fail closed on any monitor error
        print(
            json.dumps(
                {
                    "status": (
                        "STOP_REQUIRED"
                        if args.mode == "monitor"
                        else "PREFLIGHT_FAILED"
                    ),
                    "training_started": False,
                    "error": repr(exc),
                    "action": "owning reviewed supervisor must stop only its run; no automatic restart/checkpoint",
                },
                indent=2,
            )
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
