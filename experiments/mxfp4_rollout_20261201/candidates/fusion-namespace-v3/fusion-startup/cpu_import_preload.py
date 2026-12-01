#!/usr/bin/env python3
"""Run the genuine M64 no-GPU import gate with explicit CPU arch metadata.

Invoke as ``python -S cpu_import_preload.py --arch gfx950 ...`` so the target
architecture metadata and hipcc environment guard are ready before Python
executes the production fusion ``sitecustomize``. This entry point does not
enumerate devices, initialize CUDA, or synthesize an import-gate receipt.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import runpy
import site
import sys


_GPU_VISIBILITY = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
CPU_IMPORT_MODEL_GATE_EVENTS_PATH = "/cbp/fusion-import-preflight/model-gate-events.jsonl"


def assert_cpu_device_isolation() -> None:
    """Fail before imports unless device files are absent and hidden."""
    if Path("/dev/kfd").exists():
        raise RuntimeError("CPU import preload refuses a visible /dev/kfd")
    for name in _GPU_VISIBILITY:
        if os.environ.get(name) != "-1":
            raise RuntimeError(f"CPU import preload requires {name}=-1")


def assert_torch_cuda_uninitialized() -> None:
    """Require Torch's non-probing CUDA initialization flag to be false."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("CPU import preload requires importable PyTorch") from exc
    cuda = getattr(torch, "cuda", None)
    is_initialized = getattr(cuda, "is_initialized", None)
    if not callable(is_initialized) or is_initialized() is not False:
        raise RuntimeError("CPU import preload requires torch.cuda.is_initialized() == False")


def initialize_cpu_site_and_check_torch() -> None:
    """Initialize Python site paths before importing Torch on a ``-S`` run."""
    site.venv(set())
    site.addsitepackages(set())
    assert_torch_cuda_uninitialized()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, help="explicit target architecture metadata, e.g. gfx950")
    parser.add_argument("--native-sitecustomize", required=True, type=Path)
    parser.add_argument("--import-gate", required=True, type=Path)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"gfx[0-9]{3,4}", args.arch):
        parser.error("--arch must be a gfx architecture token such as gfx950")
    for name in ("native_sitecustomize", "import_gate"):
        path = getattr(args, name)
        try:
            resolved = path.resolve(strict=True)
        except FileNotFoundError:
            parser.error(f"--{name.replace('_', '-')} does not exist: {path}")
        if not resolved.is_file():
            parser.error(f"--{name.replace('_', '-')} is not a file: {resolved}")
        setattr(args, name, resolved)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    assert_cpu_device_isolation()

    # With ``python -S``, Torch is unavailable until site paths are added.
    # Keep the device checks above import-free, then initialize paths before
    # importing Torch or AITER.
    initialize_cpu_site_and_check_torch()

    # Install before the approved startup and AITER imports. The wrapper only
    # changes the environment passed to direct hipcc check_output children.
    from hipcc_env_guard import install

    if install() is not True:
        raise RuntimeError("M64 hipcc child environment guard failed to install")

    # Preload explicit architecture metadata before sitecustomize.
    os.environ["GPU_ARCHS"] = args.arch
    runpy.run_path(str(args.native_sitecustomize))
    import aiter.ops.triton.utils._triton.arch_info as arch_info

    arch_info._CACHED_ARCH = args.arch
    print(f"M64_CPU_ARCH_METADATA_PRELOADED={args.arch}", flush=True)

    # This executes the package's real sitecustomize. Its bootstrap writes the
    # normal PID receipt; the real import gate below verifies it and CUDA state.
    site.main()
    sys.argv = [str(args.import_gate), "--require-no-gpu"]
    runpy.run_path(str(args.import_gate), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
