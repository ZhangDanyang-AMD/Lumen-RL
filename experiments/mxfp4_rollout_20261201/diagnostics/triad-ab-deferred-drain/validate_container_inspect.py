#!/usr/bin/env python3
"""Validate saved Docker inspect evidence against a per-container contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from outer_contract import make_model_source_receipt, validate_container


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect", type=Path, required=True)
    parser.add_argument("--expectation", type=Path, required=True)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--model-source-receipt-out", type=Path)
    parser.add_argument("--result-out", type=Path, required=True)
    args = parser.parse_args()
    inspect = json.loads(args.inspect.read_text(encoding="utf-8"))
    expectation = json.loads(args.expectation.read_text(encoding="utf-8"))
    result = validate_container(
        inspect,
        image_id=expectation["image_id"],
        name=expectation["name"],
        run_tag=expectation["run_tag"],
        expected_mounts=expectation["expected_mounts"],
        expected_env=expectation["expected_env"],
        expected_devices=expectation["expected_devices"],
        expected_command=expectation["expected_command"],
        purpose=expectation["purpose"],
        final=args.final,
    )
    if args.model_source_receipt_out:
        source = expectation["model_source"]
        receipt = make_model_source_receipt(
            inspect,
            model_source_path=source["source_host_path"],
            container_model_path=source["container_path"],
            config_path=source["config_path"],
        )
        if args.model_source_receipt_out.exists():
            existing = json.loads(args.model_source_receipt_out.read_text(encoding="utf-8"))
            if existing != receipt:
                raise RuntimeError("pre-attested model mount receipt differs from this container inspect")
        else:
            args.model_source_receipt_out.parent.mkdir(parents=True, exist_ok=True)
            args.model_source_receipt_out.write_text(
                json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        result["model_source_receipt"] = receipt
    args.result_out.parent.mkdir(parents=True, exist_ok=True)
    args.result_out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
