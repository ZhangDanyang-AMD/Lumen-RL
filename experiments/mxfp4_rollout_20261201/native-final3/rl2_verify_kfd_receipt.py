#!/usr/bin/env python3
"""Verify a fresh same-image, unskipped eight-device KFD smoke receipt."""
from __future__ import annotations
import datetime as dt
import hashlib
import json
import socket
import sys
import time
from pathlib import Path

def fail(message: str) -> None:
    raise SystemExit("NO-GO KFD receipt: " + message)

if len(sys.argv) != 4:
    fail("usage: receipt.json expected-image-id output.json")
src = Path(sys.argv[1])
expected_image = sys.argv[2]
out = Path(sys.argv[3])
try:
    raw = src.read_bytes()
    d = json.loads(raw)
except Exception as exc:
    fail(f"cannot read JSON receipt ({exc})")
if d.get("status") != "pass" or d.get("skip_used") is not False:
    fail("status must be pass and skip_used must be false")
if d.get("image_id") != expected_image:
    fail(f"image_id mismatch: {d.get('image_id')!r}")
if d.get("device_count") != 8 or d.get("gpu_smoke_kernel_sums") != [136] * 8:
    fail("must report eight devices and gpu_smoke_kernel_sums=[136]*8")
host = str(d.get("host", ""))
local_host = socket.gethostname()
if not host or host.split(".", 1)[0].lower() != local_host.split(".", 1)[0].lower():
    fail(f"receipt host {host!r} does not match this host {local_host!r}")
timestamp = d.get("timestamp_utc")
if not isinstance(timestamp, str) or not (timestamp.endswith("Z") or timestamp.endswith("+00:00")):
    fail("timestamp_utc must be RFC3339 UTC (Z or +00:00)")
try:
    stamp = dt.datetime.fromisoformat(timestamp[:-1] + "+00:00" if timestamp.endswith("Z") else timestamp).timestamp()
except ValueError:
    fail("timestamp_utc is malformed")
age = time.time() - stamp
if age < -30 or age > 300:
    fail(f"receipt age is outside [-30, 300] seconds: {age:.1f}s")
verified = dict(d)
verified["verified_on_host"] = local_host
verified["verified_utc"] = dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
verified["receipt_sha256"] = hashlib.sha256(raw).hexdigest()
verified["age_seconds_at_verification"] = round(age, 3)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(verified, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print("KFD_PREFLIGHT_RECEIPT " + json.dumps({"status": "pass", "image_id": expected_image,
      "host": host, "device_count": 8, "skip_used": False,
      "age_seconds": round(age, 3), "receipt_sha256": verified["receipt_sha256"]}, sort_keys=True), flush=True)
