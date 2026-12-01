#!/usr/bin/env python3
"""Parse one aggregate-only rocm-smi snapshot for the Rack65 idle gate."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path
from typing import Any


def parse_snapshot(text: str, *, expected_devices: int = 8, max_vram_bytes: int = 1 << 30) -> dict[str, Any]:
    use: dict[int, float] = {}
    vram: dict[int, int] = {}
    current_gpu: int | None = None
    for line in text.splitlines():
        gpu = re.search(r"GPU\[(\d+)\]", line)
        if gpu:
            current_gpu = int(gpu.group(1))
        use_match = re.search(r"GPU use\s*\(%\)\s*:\s*(\d+(?:\.\d+)?)", line, re.IGNORECASE)
        if use_match and current_gpu is not None:
            if current_gpu in use:
                raise ValueError(f"duplicate GPU utilization record for GPU {current_gpu}")
            use[current_gpu] = float(use_match.group(1))
        mem_match = re.search(r"VRAM Total Used Memory\s*\(B\)\s*:\s*(\d+)", line, re.IGNORECASE)
        if mem_match and current_gpu is not None:
            if current_gpu in vram:
                raise ValueError(f"duplicate VRAM record for GPU {current_gpu}")
            vram[current_gpu] = int(mem_match.group(1))

    expected = set(range(expected_devices))
    problems: list[str] = []
    if set(use) != expected:
        problems.append(f"utilization records must cover exactly GPUs 0..{expected_devices - 1}")
    if set(vram) != expected:
        problems.append(f"VRAM records must cover exactly GPUs 0..{expected_devices - 1}")
    if any(value != 0 for value in use.values()):
        problems.append("at least one GPU has nonzero aggregate utilization")
    if any(value > max_vram_bytes for value in vram.values()):
        problems.append(f"at least one GPU exceeds the {max_vram_bytes}-byte idle VRAM allowance")
    return {
        "status": "pass" if not problems else "fail",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "gpu_use_pct": use,
        "vram_used_bytes": vram,
        "max_idle_vram_bytes": max_vram_bytes,
        "problems": problems,
        "evidence_scope": "aggregate-only rocm-smi utilization and VRAM; no process enumeration",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = parse_snapshot(args.input.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:
        result = {
            "status": "fail",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "problems": [f"snapshot parse failed: {type(exc).__name__}: {exc}"],
            "evidence_scope": "aggregate-only rocm-smi utilization and VRAM; no process enumeration",
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
