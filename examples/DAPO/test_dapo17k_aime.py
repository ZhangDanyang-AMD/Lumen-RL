"""CPU-only recipe and actual Ray evaluation-trigger regressions."""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest

from prepare_dapo17k_aime import build_config, check_rows, unique_training_rows

ROOT = Path(__file__).resolve().parents[2]


def row(problem, answer='1'):
    return {'prompt': [{'role': 'user', 'content': problem}],
            'reward_model': {'ground_truth': answer}, 'extra_info': {'index': problem}}


class RecipeTests(unittest.TestCase):
    def test_only_intended_config_lines_change(self):
        reference = (ROOT.parent / 'results/long-rl-20261103-1525/remote-cold-reference.yaml').read_text()
        result = build_config(reference, 5, 8, 0.0)
        restored = result.split('\n', 1)[1].replace('14 prompts x 8 generations', '14 prompts x 4 generations')
        restored = restored.replace('    num_generations: 8', '    num_generations: 4')
        restored = restored.replace('val_dataset: "${oc.env:AIME_FILE}"', 'val_dataset: ""')
        restored = restored.replace('val_steps: 5', 'val_steps: 0')
        restored = restored.replace('  num_samples: 0\n  num_generations: 8\n  temperature: 0.0', '  num_samples: 0')
        self.assertEqual(restored, reference)
        self.assertIn('enabled: false\n  num_samples: 0', result)

    def test_reject_drift_and_bad_decisions(self):
        with self.assertRaises(ValueError):
            build_config('', 2, 1, 0)
        with self.assertRaises(ValueError):
            build_config('', 0, 1, 0)

    def test_dedup_is_explicit_and_nonmutating(self):
        train = [row('train')]
        evaluation = [row('eval'), row('eval')]
        before = copy.deepcopy((train, evaluation))
        selected, count = check_rows(train, evaluation, 'unique')
        self.assertEqual((len(selected), count), (1, 1))
        self.assertEqual(len(check_rows(train, evaluation, 'publisher-repeated')[0]), 2)
        self.assertEqual((train, evaluation), before)

    def test_reject_overlap_conflict_and_bad_rows(self):
        for train, evaluation in [([row('a b')], [row('ab')]),
                                  ([row('x')], [row('y'), row('y', '2')]),
                                  ([row('')], [row('y')])]:
            with self.assertRaises(ValueError):
                check_rows(train, evaluation, 'unique')

    def test_actual_ray_trigger_runs_after_sync(self):
        source = (ROOT / 'lumenrl/trainer/rl_trainer.py').read_text()
        tree = ast.parse(source)
        trainer = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RLTrainer')
        methods = [n for n in trainer.body if isinstance(n, ast.FunctionDef)]
        ray = next(n for n in methods if any(isinstance(k, ast.Constant) and isinstance(k.value, str) and 'ray-controller) finished' in k.value for k in ast.walk(n)))
        trigger = next(n for n in ast.walk(ray) if isinstance(n, ast.If) and 'val_steps > 0' in ast.unparse(n.test))
        sync_lines = [n.lineno for n in ast.walk(ray) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == '_sync_weights_ipc']
        self.assertLess(max(sync_lines), trigger.lineno)
        code = compile(ast.fix_missing_locations(ast.Module(body=[trigger], type_ignores=[])), '<actual-ray-eval-trigger>', 'exec')
        calls = []
        fake = SimpleNamespace(run_validation=lambda: calls.append(True) or {'val/score_mean': 0.5})
        for step in range(10):
            metrics = {}
            exec(code, {'val_steps': 5, 'step': step, 'self': fake, 'metrics': metrics})
            self.assertEqual(bool(metrics), (step + 1) in (5, 10))
        self.assertEqual(len(calls), 2)
        exec(code, {'val_steps': 0, 'step': 0, 'self': fake, 'metrics': {}})
        self.assertEqual(len(calls), 2)

    def test_stable_training_dedup(self):
        a, b = row('first'), row('second')
        self.assertEqual(unique_training_rows(r for r in [a, b, a, b]), [a, b])
        with self.assertRaises(ValueError):
            unique_training_rows([a, row('first', '2')])

    def test_missing_ground_truth_is_not_stringified(self):
        for answer in (None, '', ' ', 0):
            with self.assertRaises(ValueError):
                unique_training_rows([row('problem', answer)])
        self.assertEqual(unique_training_rows([row('problem', '0')]), [row('problem', '0')])

    def test_publisher_wrapper_overlap_rejected(self):
        prefix = 'Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.'
        suffix = 'Remember to put your answer on its own line after "Answer:".'
        wrapped = row(prefix + '\n\nFind x.\n\n' + suffix)
        with self.assertRaises(ValueError):
            check_rows([wrapped], [row('Find x.')], 'unique')

    def test_distinct_source_labels_preserved_and_reported(self):
        a, b = row('same question', '64'), row('same question', '6')
        a['extra_info']['index'] = 'source-a'
        b['extra_info']['index'] = 'source-b'
        audit = {}
        self.assertEqual(unique_training_rows([a, b, a, b], audit), [a, b])
        self.assertEqual(audit['conflicting_prompt_count'], 1)
        self.assertEqual(audit['unique_source_ids'], 2)
        self.assertEqual(audit['repetitions_min'], 2)
        self.assertEqual(audit['repetitions_max'], 2)
        changed = copy.deepcopy(a)
        changed['ability'] = 'different metadata'
        with self.assertRaises(ValueError):
            unique_training_rows([a, changed])


if __name__ == '__main__':
    unittest.main()
