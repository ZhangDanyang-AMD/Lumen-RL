"""Create a new per-question n=1 validation recipe without changing training."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import yaml


def configure_mean1(config):
    """Keep the existing five-step schedule and all settings except eval n."""
    if config.get("val_steps") != 5:
        raise ValueError("Expected the existing val_steps=5 reference")
    if not config.get("val_dataset"):
        raise ValueError("A validation dataset is required")
    evaluation = config.get("eval")
    if not isinstance(evaluation, dict) or evaluation.get("enabled") is not False:
        raise ValueError("Use val_steps only; disable the duplicate EvalCallback")
    if (
        type(evaluation.get("num_generations")) is not int
        or evaluation["num_generations"] < 1
    ):
        raise ValueError("Expected a positive explicit eval.num_generations")
    result = copy.deepcopy(config)
    result["eval"]["num_generations"] = 1
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.read_bytes()
    config = yaml.safe_load(source)
    candidate = configure_mean1(config)
    receipt = args.output.with_suffix(args.output.suffix + ".validation.json")
    if args.output.exists() or receipt.exists():
        raise FileExistsError("Preserve old recipes and receipts; choose a new output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(candidate, stream, sort_keys=False)
    report = {
        "source": str(args.source),
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "changes": {
            "eval.num_generations": {
                "before": config["eval"]["num_generations"],
                "after": 1,
            }
        },
        "val_steps": 5,
        "metric": "val-core/math_dapo/acc/mean@1",
        "training_settings_unchanged": True,
        "launched": False,
        "warning": "This changes evaluation sampling count, not old mean@8 records. Runtime paths still require a fresh validated launch root.",
    }
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
