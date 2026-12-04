"""Prepare an isolated frozen MXFP4 run; never starts Docker, Ray or a GPU.

Run on the remote host with existing canonical parquet files (pyarrow required).
Confirmed cadence5/n8; preserve greedy temperature0; use unique train/eval problems.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

SOURCES = {
    "train": {"repo": "BytedTsinghua-SIA/DAPO-Math-17k", "revision": "65877096c24ffa7abc4e4fa5edb95cf3413a5674", "sha256": "534375d6bb8630d22ab46a56e11f2ffec1d288d8f7d04099bc82d68948705941"},
    "eval": {"repo": "BytedTsinghua-SIA/AIME-2024", "revision": "aa49075e24ad594b79fdf0bdcefa735c2181be67", "sha256": "12154e38a716d12db5731f9a022ae69a610c4f7d0e0dcc04e902887a686877e7"},
}
TRAINER_SHA = "3056724b11f4026165cfc3ca7831c92ecdaa3e367362e35cc61fc66eb0ff9a74"


def sha(path):
    with Path(path).open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
        return digest.hexdigest()


def row_key(row):
    """Normalize whitespace and the publisher's wrapper, not mathematical text."""
    messages = row["prompt"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected nonempty chat prompt list")
    if any(not isinstance(m, dict) or not isinstance(m.get('content'), str)
           or not isinstance(m.get('role'), str) for m in messages):
        raise ValueError('Expected string chat roles/content')
    text = "\n".join(m["content"] for m in messages if m["role"] == "user")
    prefix = 'Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.'
    suffix = 'Remember to put your answer on its own line after "Answer:".'
    text = text.strip().removeprefix(prefix).strip().removesuffix(suffix).strip()
    reward = row.get('reward_model')
    answer = reward.get('ground_truth') if isinstance(reward, dict) else None
    if not text or not isinstance(answer, str) or not answer.strip():
        raise ValueError("Missing problem or nonempty string ground truth")
    return re.sub(r"\s+", "", text)


def unique_training_rows(rows, audit=None):
    """Remove exact repeats of publisher IDs, never resolve distinct source labels."""
    unique, repetitions = {}, {}
    for row in rows:
        row_key(row)
        info = row.get('extra_info')
        ident = info.get('index') if isinstance(info, dict) else None
        if not isinstance(ident, str) or not ident:
            raise ValueError('Missing stable publisher source ID')
        if ident in unique and row != unique[ident]:
            raise ValueError(f'Publisher ID has inconsistent full records: {ident}')
        unique.setdefault(ident, row)
        repetitions[ident] = repetitions.get(ident, 0) + 1
    prompts = {}
    for ident, row in unique.items():
        key = json.dumps(row['prompt'], sort_keys=True, ensure_ascii=False)
        prompts.setdefault(key, {}).setdefault(row['reward_model']['ground_truth'], []).append(ident)
    conflicts = [{'prompt_sha256': hashlib.sha256(p.encode()).hexdigest(), 'answers_and_ids': labels}
                 for p, labels in prompts.items() if len(labels) > 1]
    if audit is not None:
        audit.update(unique_source_ids=len(unique), unique_exact_prompts=len(prompts),
                     repetitions_min=min(repetitions.values(), default=0),
                     repetitions_max=max(repetitions.values(), default=0),
                     conflicting_prompt_count=len(conflicts), conflicting_prompts=conflicts)
    return list(unique.values())


def check_rows(train, evaluation, layout):
    train_keys = {row_key(r) for r in train}
    unique = {}
    for row in evaluation:
        key = row_key(row)
        if key in unique and row["reward_model"]["ground_truth"] != unique[key]["reward_model"]["ground_truth"]:
            raise ValueError("Conflicting AIME answers")
        unique.setdefault(key, row)
    overlap = train_keys.intersection(unique)
    if overlap:
        raise ValueError(f"Train/eval overlap: {len(overlap)} normalized problems; choose remediation explicitly")
    if layout not in ("unique", "publisher-repeated"):
        raise ValueError("Choose AIME repetition policy")
    return list(unique.values()) if layout == "unique" else evaluation, len(unique)


def build_config(reference, cadence, generations, temperature):
    if cadence < 1 or generations < 1 or temperature < 0:
        raise ValueError("Invalid evaluation settings")
    replacements = {
        '    num_generations: 4': '    num_generations: 8',
        'val_dataset: ""': 'val_dataset: "${oc.env:AIME_FILE}"',
        'val_steps: 0': f'val_steps: {cadence}',
        '  num_samples: 0': f'  num_samples: 0\n  num_generations: {generations}\n  temperature: {temperature}',
    }
    if 'num_training_steps: 10' not in reference or 'save_steps: 9' not in reference:
        raise ValueError("Expected frozen ten-update reference")
    for old, new in replacements.items():
        if reference.count(old) != 1:
            raise ValueError(f"Reference drift: {old}")
        reference = reference.replace(old, new)
    return '# Independent DAPO17K + AIME path. eval.enabled=false avoids duplicate callback; val_steps drives Ray eval.\n' + reference.replace('14 prompts x 4 generations', '14 prompts x 8 generations')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=Path('/dev/shm/xlong1103'))
    parser.add_argument('--train-parquet', type=Path, required=True)
    parser.add_argument('--aime-parquet', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--eval-every', type=int, choices=[5], default=5)
    parser.add_argument('--eval-generations', type=int, choices=[8], default=8)
    parser.add_argument('--eval-temperature', type=float, choices=[0.0], default=0.0,
                        help='Preserve current greedy default; colleague temperature is unknown')
    parser.add_argument('--aime-layout', choices=['unique'], default='unique')
    parser.add_argument('--accept-existing-prompt-format', action='store_true', required=True,
                        help='Keep publisher chat messages and current tokenizer/Answer suffix logic; not colleague parity')
    args = parser.parse_args()
    root = args.output.resolve()
    if root.exists():
        raise ValueError('Output must be new; no active files/checkpoints may be overwritten')
    if root.parent != Path('/dev/shm') or len(root.name) > 16:
        raise ValueError('Use a new short /dev/shm/<name> root for Ray socket paths')
    for kind, path in [('train', args.train_parquet), ('eval', args.aime_parquet)]:
        if sha(path) != SOURCES[kind]['sha256']:
            raise ValueError(f'{kind} is not the pinned canonical parquet; do not guess its version')
    if sha(args.reference / 'runtime/lumenrl/trainer/rl_trainer.py') != TRAINER_SHA:
        raise ValueError('Frozen runtime drift')
    config = build_config((args.reference / 'cold.yaml').read_text(), args.eval_every,
                          args.eval_generations, args.eval_temperature)
    import pyarrow.parquet as pq
    train_file = pq.ParquetFile(args.train_parquet)
    source_train_count = train_file.metadata.num_rows
    # Retain only distinct prompts plus one bounded batch, not 1.79M Python rows.
    train_rows = (row for batch in train_file.iter_batches(batch_size=4096)
                  for row in batch.to_pylist())
    training_audit = {}
    train = unique_training_rows(train_rows, training_audit)
    evaluation = pq.read_table(args.aime_parquet).to_pylist()
    if not train or not evaluation:
        raise ValueError('Empty dataset')
    if len(train) != 17917:
        raise ValueError(f'Expected 17,917 distinct publisher source IDs, found {len(train)}; inspect instead of guessing')
    selected, unique_count = check_rows(train, evaluation, args.aime_layout)
    if len(selected) != 30 or args.aime_layout != 'unique':
        raise ValueError('This recipe evaluates the 30 unique AIME2024 problems')
    # Stable publisher-repeat removal only; no truncation or prompt rewriting.
    root.mkdir()
    for name in ('tmp', 'checkpoints', 'cold'):
        (root / name).mkdir()
    shutil.copytree(args.reference / 'triton', root / 'triton')
    shutil.copytree(args.reference / 'runtime', root / 'runtime', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name, rows in [('train', train), ('aime', selected)]:
        with (root / f'{name}.jsonl').open('x') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
    (root / 'cold.yaml').write_text(config)
    env = json.loads((args.reference / 'cold-launch-env.json').read_text())
    for key, value in list(env.items()):
        env[key] = value.replace(str(args.reference), str(root))
    env.update(TRAIN_FILE=str(root / 'train.jsonl'), AIME_FILE=str(root / 'aime.jsonl'),
               LUMEN_SWANLAB_RUN_NAME=f'qwen3-8b-mxfp4-dapo17k-{root.name}')
    (root / 'launch-env.json').write_text(json.dumps(env, indent=2))
    report = {'sources': SOURCES, 'train_source_rows': source_train_count,
              'train_rows': len(train), 'training_dedup': 'stable publisher ID; full-record repeats only',
              'training_audit': training_audit,
              'aime_source_rows': len(evaluation),
              'aime_unique_problems': unique_count, 'aime_selected_rows': len(selected),
              'aime_layout': args.aime_layout, 'normalized_exact_overlap': 0,
              'overlap_limit': 'Whitespace/publisher-wrapper normalized exact match; not semantic decontamination',
              'eval_every': args.eval_every, 'eval_generations': args.eval_generations,
              'eval_temperature': args.eval_temperature, 'eval_cap': 0,
              'colleague_parity': 'Not established', 'effective_scheduler': 'unchanged cosine/1000',
              'files': {name: sha(root / name) for name in ('train.jsonl', 'aime.jsonl', 'cold.yaml')}}
    (root / 'preparation.json').write_text(json.dumps(report, indent=2))
    shutil.copyfile(Path(__file__).with_name('launch_dapo17k_aime.py'), root / 'launch.py')
    print(json.dumps(report, indent=2))
    print('Prepared only. Do not launch until GPU/container ownership and evaluation choices are confirmed.')


if __name__ == '__main__':
    main()
