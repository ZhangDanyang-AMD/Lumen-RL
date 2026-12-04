"""Explicit, one-shot entry inside the existing training container. Never controls Docker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confirm-idle-owned-gpus', action='store_true', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / 'preparation.json').read_text())
    for name, expected in manifest['files'].items():
        with (root / name).open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
                raise ValueError(f'Prepared file drift: {name}')
    if any((root / 'checkpoints').iterdir()):
        raise ValueError('Cold-start path only; refusing existing checkpoints')
    # Exclusive marker also prevents two invocations from using this run root.
    with (root / 'launch-started').open('x') as f:
        f.write('Explicit launch requested\n')
    env = dict(os.environ)
    env.update(json.loads((root / 'launch-env.json').read_text()))
    env.pop('CUDA_VISIBLE_DEVICES', None)  # Same as frozen run_long.py.
    # Inherit SWANLAB_API_KEY without printing or serializing it.
    with (root / 'cold.log').open('x') as log:
        code = subprocess.call([sys.executable, '-u', '-m', 'lumenrl.trainer.main',
                                '--config', str(root / 'cold.yaml')],
                               cwd=root / 'cold', env=env, stdout=log, stderr=subprocess.STDOUT)
    raise SystemExit(code)


if __name__ == '__main__':
    main()
