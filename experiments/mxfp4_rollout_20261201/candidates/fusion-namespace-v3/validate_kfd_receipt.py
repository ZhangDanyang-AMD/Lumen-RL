#!/usr/bin/env python3
"""Validate KFD smoke freshness from any caller working directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from outer_contract import validate_kfd_receipt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    result = validate_kfd_receipt(receipt, host=args.host)
    args.output.write_text(json.dumps(result, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
