#!/usr/bin/env python3
"""Require post-step-1 successful B64 graph replay on all rollout workers."""
from __future__ import annotations

import argparse
import ast
import json
import re
from collections import defaultdict
from pathlib import Path

PINNED_GRAPH_SHA256 = "fcc3110bc78b7a9ce42931833326f7de0129942f2b3c7b03fad05fc83fe67938"
EXPECTED_REPLICAS = {str(i) for i in range(8)}


def fail(message: str) -> None:
    raise SystemExit("NO-GO graph replay receipt: " + message)


def _literal_after(line: str, marker: str):
    try:
        return ast.literal_eval(line.split(marker, 1)[1].strip())
    except (ValueError, SyntaxError, IndexError) as exc:
        fail(f"malformed {marker.strip()} receipt: {exc}")


def validate(log_path: Path, *, native_mxfp4: bool) -> dict:
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    events = []
    startup: dict[str, dict] = {}
    first_sync_index = None
    refit_by_replica: dict[str, dict] = {}
    generation = None
    for index, line in enumerate(lines):
        marker = "RL2_GRAPH_SUCCESS "
        if marker in line:
            try:
                row = json.loads(line.split(marker, 1)[1])
            except json.JSONDecodeError as exc:
                fail(f"malformed graph event: {exc}")
            if row.get("key") == [64, 0] and row.get("region_graph_sha256") == PINNED_GRAPH_SHA256:
                if row.get("event") not in {"capture", "replay"} or row.get("segments", 0) <= 0:
                    fail(f"invalid selected B64 graph evidence: {row}")
                events.append((index, row))
        if native_mxfp4:
            start = re.search(r"NATIVE_MXFP4_STARTUP_RECEIPTS replica=(\d+) records=", line)
            if start:
                rows = _literal_after(line, "records=")
                if not isinstance(rows, list) or len(rows) != 1:
                    fail(f"native startup receipt must contain one TP1 row: {rows!r}")
                row = rows[0]
                replica = start.group(1)
                if (row.get("mxfp4_2d_target_count") != 144 or not row.get("refit_installed")
                        or not isinstance(row.get("pid"), int)):
                    fail(f"invalid native startup receipt for replica {replica}: {row}")
                startup[replica] = row
            if "native_mxfp4_weight_sync " in line and " per_rank=" in line:
                rows = _literal_after(line, "per_rank=")
                if not isinstance(rows, list) or len(rows) != 8:
                    continue
                if any(row.get("mxfp4_2d_target_count") != 144 or not row.get("refit_installed")
                       or not isinstance(row.get("pid"), int) for row in rows):
                    continue
                ranks = {str(row.get("replica_rank")): row for row in rows}
                generations = {row.get("refit_generation") for row in rows}
                if (set(ranks) != EXPECTED_REPLICAS or len(generations) != 1
                        or not all(isinstance(g, int) and g > 0 for g in generations)):
                    continue
                if first_sync_index is None:
                    first_sync_index = index
                    refit_by_replica = ranks
                    generation = next(iter(generations))

    selected = defaultdict(lambda: defaultdict(list))
    for index, row in events:
        replica = str(row.get("replica"))
        if replica in EXPECTED_REPLICAS:
            selected[replica][row["event"]].append((index, row))
    if set(selected) != EXPECTED_REPLICAS:
        fail(f"selected B64 events cover replicas {sorted(selected)}, expected 0..7")

    accepted = {}
    for replica in sorted(EXPECTED_REPLICAS, key=int):
        captures = selected[replica]["capture"]
        if not captures:
            fail(f"replica {replica} has no successful B64 graph capture")
        if native_mxfp4:
            if set(startup) != EXPECTED_REPLICAS or first_sync_index is None:
                fail("native arm lacks complete startup or committed refit receipts")
            expected_pid = refit_by_replica[replica]["pid"]
            if startup[replica]["pid"] != expected_pid:
                fail(f"replica {replica} startup/refit worker PID changed")
            replay = next((entry for entry in selected[replica]["replay"]
                           if entry[0] > first_sync_index
                           and entry[1].get("window") == "post_step1"
                           and entry[1].get("pid") == expected_pid), None)
            if replay is None:
                fail(f"replica {replica} has no post-step-1 B64 replay after committed refit")
            if not any(entry[1].get("pid") == expected_pid for entry in captures):
                fail(f"replica {replica} capture receipt does not match refit worker PID")
            accepted[replica] = replay[1]
        else:
            replay = next((entry for entry in selected[replica]["replay"]
                           if entry[1].get("window") == "post_step1"), None)
            if replay is None:
                fail(f"BF16 replica {replica} has no B64 replay after callback step 1")
            if not any(entry[1].get("pid") == replay[1].get("pid") for entry in captures):
                fail(f"BF16 replica {replica} capture/replay worker PID differs")
            accepted[replica] = replay[1]

    result = {
        "schema": "rl2-native-graph-receipts/v2",
        "log": str(log_path.resolve()),
        "selected_key": [64, 0],
        "region_graph_sha256": PINNED_GRAPH_SHA256,
        "replay_window": "after_callback_step_1",
        "replicas": {replica: {"pid": accepted[replica]["pid"],
                                "phase": accepted[replica].get("phase"),
                                "segments": accepted[replica]["segments"],
                                "successful_replay_count": accepted[replica].get("replay_count"),
                                "window": accepted[replica].get("window")}
                     for replica in sorted(EXPECTED_REPLICAS, key=int)},
    }
    if native_mxfp4:
        result["post_refit"] = {"rank_count": 8, "generation": generation,
                                "targets_per_rank": 144,
                                "pids": {r: refit_by_replica[r]["pid"] for r in sorted(EXPECTED_REPLICAS, key=int)}}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--native-mxfp4", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.log, native_mxfp4=args.native_mxfp4)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("NATIVE_GRAPH_RECEIPTS_VALID " + json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
