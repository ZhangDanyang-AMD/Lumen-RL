"""Validate the worker's aggregate M64 split/fused correctness receipt."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from m64_fusion_contract import validate_file


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    args = parser.parse_args()
    try:
        receipt = validate_file(args.input)
    except (RuntimeError, OSError, ValueError) as error:
        print(f"NO-GO: {error}", file=sys.stderr)
        return 2
    print(json.dumps({
        "status": "complete",
        "schema": receipt["schema"],
        "arm": receipt["arm"],
        "verified_layers_per_context": 36,
        "verified_contexts": ["2048"],
        "elapsed_time_qualification": "none",
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
