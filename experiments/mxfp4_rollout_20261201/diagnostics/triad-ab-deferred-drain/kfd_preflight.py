#!/usr/bin/env python3
"""Fresh, unskipped Rack65 all-device KFD smoke for the model gate."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path


def run_kfd_smoke(host: str, image_id: str) -> dict:
    report = {
        "schema": "native-caller-model-gate-kfd-v1",
        "status": "fail",
        "host": host,
        "image_id": image_id,
        "skip_used": bool(os.environ.get("RACK65_SKIP_EXTERNAL_KFD_PREFLIGHT_BY_USER_DECISION")),
        "host_kfd_node": os.environ.get("CBP_HOST_KFD_NODE_VERIFIED") == "1",
        "container_kfd_access": False,
        "device_count": 0,
        "gpu_smoke_kernel_sums": [],
        "timestamp_utc": None,
    }
    if not image_id.startswith("sha256:") or report["skip_used"]:
        raise RuntimeError("pinned image and an unskipped KFD preflight are required")
    if not report["host_kfd_node"]:
        raise RuntimeError("outer runner did not verify its host /dev/kfd node")
    fd = os.open("/dev/kfd", os.O_RDWR | getattr(os, "O_CLOEXEC", 0))
    os.close(fd)
    report["host_kfd_node"] = True
    report["container_kfd_access"] = True

    import torch

    count = int(torch.cuda.device_count())
    report["device_count"] = count
    if count != 8:
        raise RuntimeError(f"expected 8 visible devices, got {count}")
    sums = []
    for index in range(count):
        torch.cuda.set_device(index)
        props = torch.cuda.get_device_properties(index)
        arch = str(getattr(props, "gcnArchName", ""))
        if not arch.startswith("gfx950"):
            raise RuntimeError(f"visible device {index} is not gfx950: {arch}")
        observed = int(torch.arange(1, 17, dtype=torch.int32, device=f"cuda:{index}").sum().item())
        if observed != 136:
            raise RuntimeError(f"visible device {index} returned invalid smoke sum: {observed}")
        torch.cuda.synchronize(index)
        sums.append(observed)
    report["gpu_smoke_kernel_sums"] = sums
    report["arch"] = "gfx950"
    report["torch_version"] = str(torch.__version__)
    report["status"] = "pass"
    report["timestamp_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_kfd_smoke(args.host, args.image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
