#!/usr/bin/env python3
"""Match Rack65's saved GPU map to live DRM sysfs without process inspection."""

from __future__ import annotations

import json
import hashlib
import re
import sys
from pathlib import Path


EXPECTED_SELECTED = {"render": "renderD128", "unique_id": "32a6661453f47532", "pci": "0000:75:00.0"}


def verify(mapping_path: str | Path, *, drm_root: str | Path = "/dev/dri", sys_root: str | Path = "/sys/class/drm") -> dict:
    mapping_path = Path(mapping_path)
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    physical = mapping.get("physical")
    if not isinstance(physical, dict) or set(physical) != {str(index) for index in range(8)}:
        raise RuntimeError("Rack65 physical GPU map must enumerate exactly eight cards")
    selected = physical.get("3") or {}
    if {key: selected.get(key) for key in EXPECTED_SELECTED} != EXPECTED_SELECTED:
        raise RuntimeError("physical map entry 3 no longer identifies the approved renderD128 GPU")
    checked = []
    for index in range(8):
        row = physical[str(index)]
        render = str(row.get("render", ""))
        unique_id = str(row.get("unique_id", "")).lower()
        pci = str(row.get("pci", "")).upper()
        if not re.fullmatch(r"renderD\d+", render) or not re.fullmatch(r"[0-9a-f]{16}", unique_id):
            raise RuntimeError(f"invalid physical GPU map entry {index}")
        dev = Path(drm_root) / render
        sysdev = Path(sys_root) / render / "device"
        if not dev.is_char_device() or not sysdev.exists():
            raise RuntimeError(f"mapped GPU device is unavailable: {render}")
        actual_uid = (sysdev / "unique_id").read_text(encoding="utf-8").strip().lower()
        actual_pci = sysdev.resolve(strict=True).name.upper()
        if (actual_uid, actual_pci) != (unique_id, pci):
            raise RuntimeError(f"live DRM identity differs from map entry {index}: {render}")
        checked.append({"physical_index": index, "render": render, "unique_id": unique_id, "pci": pci})
    return {
        "status": "pass",
        "mapping_sha256": hashlib.sha256(mapping_path.read_bytes()).hexdigest(),
        "physical_map_index_for_visible_gpu_zero": 3,
        "device_count": 8,
        "devices": checked,
    }


def main() -> int:
    report = verify(sys.argv[1])
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
