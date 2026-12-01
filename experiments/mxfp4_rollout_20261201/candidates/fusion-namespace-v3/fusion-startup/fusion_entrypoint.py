"""Reject swallowed startup failures before entering the unchanged driver."""
from pathlib import Path
import runpy
import sys


def main():
    package = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(package / "fusion-import-gate"))
    from import_gate import require_current_process
    require_current_process()
    runpy.run_module("precision_pair_driver", run_name="__main__")


if __name__ == "__main__":
    main()
