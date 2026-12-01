#!/usr/bin/env python3
"""Require three consecutive passing aggregate-only idle samples."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any


def evaluate(paths: list[Path]) -> dict[str, Any]:
    problems: list[str] = []
    rows = []
    if len(paths) != 3:
        problems.append("exactly three idle samples are required")
    for index, path in enumerate(paths, 1):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(row, dict):
                raise ValueError("sample root is not an object")
            if row.get("status") != "pass":
                problems.append(f"idle sample {index} did not pass")
            if "process enumeration" not in row.get("evidence_scope", ""):
                problems.append(f"idle sample {index} lacks aggregate-only scope receipt")
            rows.append(row)
        except Exception as exc:
            problems.append(f"idle sample {index} unavailable: {type(exc).__name__}: {exc}")
    return {
        "schema": "rack65-aggregate-idle-series-v1",
        "status": "pass" if not problems else "fail",
        "sample_count": len(rows),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "evidence_scope": "three aggregate-only rocm-smi utilization and VRAM samples; no process enumeration",
        "problems": problems,
        "samples": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("samples", nargs="+", type=Path)
    args = parser.parse_args()
    result = evaluate(args.samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
