"""Check the frozen source and CPU contracts without SSH, Docker or GPU access."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    manifest = json.loads((ROOT / 'SOURCE-PROVENANCE.json').read_text())
    for rel, row in manifest['files'].items():
        raw = (ROOT / rel).read_bytes()
        if len(raw) != row['bytes'] or hashlib.sha256(raw).hexdigest() != row['sha256']:
            raise RuntimeError(f'Copied source changed: {rel}')
    scripts = list(ROOT.rglob('*.py'))
    for path in scripts:
        compile(path.read_bytes(), str(path), 'exec')
    print(f'Provenance: {len(manifest["files"])} files; syntax: {len(scripts)} Python files', flush=True)
    suites = [
        ('native-final3', 'test_native_route_contracts.py'),
        ('final-pair-gate', 'test*.py'),
        ('checkpoint-recovery', 'test_recovery_v1.py'),
        ('candidates/gateup-binding-v3', 'test*.py'),
        ('candidates/fusion-namespace-v3', 'test_outer_contract.py'),
        ('candidates/fusion-namespace-v3/fusion-startup', 'test*.py'),
        ('diagnostics/triad-ab-deferred-drain/mx-triad-atom-v1', 'test*.py'),
        ('diagnostics/triad-c-static-rdzv', 'test_outer_contract.py'),
        ('diagnostics/triad-reducer', 'test*.py'),
        ('diagnostics/triad-b-cpu-regression', 'test*.py'),
    ]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env['PYTHONPATH'] = os.pathsep.join([
        str(ROOT / 'diagnostics/triad-ab-deferred-drain/mx-triad-atom-v1'),
        str(ROOT / 'diagnostics/triad-reducer'),
        env.get('PYTHONPATH', ''),
    ])
    env['TRIAD_MODEL_RUNNER_SOURCE'] = str(ROOT / 'diagnostics/fixtures/atom_model_runner.py')
    failures = []
    for directory, pattern in suites:
        print(f'\nCPU suite: {directory} / {pattern}', flush=True)
        result = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', '.', '-p', pattern, '-v'], cwd=ROOT / directory, env=env)
        if result.returncode:
            failures.append(directory)
    if failures:
        raise SystemExit(f'Failed suites: {failures}')
    print('\nAll selected CPU suites passed. No GPU validation is implied.')


if __name__ == '__main__':
    main()
