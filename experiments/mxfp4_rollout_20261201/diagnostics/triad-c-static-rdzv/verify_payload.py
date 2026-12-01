#!/usr/bin/env python3
"""Validate the runner package's closed file allowlist and candidate pins."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from outer_contract import verify_package_manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    result = verify_package_manifest(args.root)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
