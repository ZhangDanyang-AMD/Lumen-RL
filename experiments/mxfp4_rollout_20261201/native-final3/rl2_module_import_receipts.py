#!/usr/bin/env python3
"""Import and record source provenance for the runtime stack before training."""
from __future__ import annotations
import importlib
import json
import os
import sys
from pathlib import Path

MODULES = {
    "lumenrl": "RL2_EXPECTED_LUMENRL_ROOT",
    "atom": "RL2_EXPECTED_ATOM_ROOT",
    "lumen": "RL2_EXPECTED_LUMEN_ROOT",
    "aiter": "RL2_EXPECTED_AITER_ROOT",
}

def fail(message: str) -> None:
    raise SystemExit("NO-GO module import receipt: " + message)

def paths_for(module):
    found = []
    origin = getattr(module, "__file__", None)
    if origin:
        found.append(Path(origin).resolve())
    package_paths = getattr(module, "__path__", None)
    if package_paths:
        found.extend(Path(item).resolve() for item in package_paths)
    return list(dict.fromkeys(found))

records = {}
for name, env_name in MODULES.items():
    expected_text = os.environ.get(env_name)
    if not expected_text:
        fail(f"missing {env_name}")
    expected = Path(expected_text).resolve()
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        fail(f"import {name} failed: {type(exc).__name__}: {exc}")
    paths = paths_for(module)
    if not paths:
        fail(f"import {name} has no file or package path")
    matching = [p for p in paths if p == expected or expected in p.parents]
    if not matching:
        fail(f"{name} imported from {paths}, expected under {expected}")
    records[name] = {"expected_root": str(expected), "module_paths": [str(p) for p in paths],
                     "matched_paths": [str(p) for p in matching]}

out_text = os.environ.get("RL2_IMPORT_RECEIPT_OUTPUT")
if not out_text:
    fail("missing RL2_IMPORT_RECEIPT_OUTPUT")
receipt = {"schema": "rl2-module-import-receipts/v1", "python": sys.version,
           "executable": sys.executable, "sys_path": sys.path,
           "modules": records}
out = Path(out_text)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print("RL2_MODULE_IMPORT_RECEIPTS " + json.dumps(records, sort_keys=True), flush=True)
