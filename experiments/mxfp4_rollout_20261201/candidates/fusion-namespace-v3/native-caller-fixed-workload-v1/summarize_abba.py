"""Validate and summarize one descriptive A1/B1/B2/A2 server block."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from benchmark_contract import ABBA_ARMS, summarize_abba_block


def summarize_directory(input_dir: str | Path) -> dict[str, Any]:
    root = Path(input_dir).resolve(strict=True)
    cells = []
    files = {}
    for arm in ABBA_ARMS:
        path = root / f"{arm}.json"
        if not path.is_file():
            raise RuntimeError(f"ABBA block is missing result file for {arm}: {path}")
        raw = path.read_bytes()
        files[arm] = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
        cells.append(json.loads(raw.decode("utf-8")))
    return {
        **summarize_abba_block(cells),
        "cell_results": files,
        "diagnostic_only": True,
        "final_acceptance_changed": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    try:
        result = summarize_directory(args.input_dir)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({
            "status": result["status"],
            "candidate_minus_baseline_wall_ms": result["candidate_minus_baseline_wall_ms"],
            "candidate_minus_baseline_m32768_qkv_o_event_ms": result[
                "candidate_minus_baseline_m32768_qkv_o_event_ms"
            ],
            "candidate_minus_baseline_m2_qkv_o_event_ms": result[
                "candidate_minus_baseline_m2_qkv_o_event_ms"
            ],
            "performance_claim_allowed": False,
        }, sort_keys=True), flush=True)
    except BaseException as exc:
        print(f"ABBA_NO_GO {type(exc).__name__}: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
