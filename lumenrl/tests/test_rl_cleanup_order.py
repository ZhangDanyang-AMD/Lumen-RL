"""CPU lifecycle regression for RLTrainer.cleanup (no Ray/Torch installation needed).

Execute the actual cleanup method extracted from its source AST with resource
stand-ins. This checks ordering/idempotence, not real distributed Ray teardown.
"""
import ast
import gc
import logging
from pathlib import Path
from types import SimpleNamespace
import unittest


def cleanup_method():
    source = Path(__file__).parents[1] / 'trainer' / 'rl_trainer.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'RLTrainer')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'cleanup')
    scope = {'gc': gc, 'logger': logging.getLogger('cleanup-test'),
             'torch': SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), scope)
    return scope['cleanup']


def fixture(actor=True, ref=True, rollout=True, fail_rollout=False):
    calls = []
    state = {'ray_active': True}

    def operation(label):
        calls.append(label)
        if not state['ray_active']:
            calls.append('unwanted_ray_auto_init')
            raise RuntimeError('Ray API invoked after cluster shutdown')
        if label == 'rollout' and fail_rollout:
            raise RuntimeError('Simulated rollout shutdown failure')

    def shutdown_cluster():
        calls.append('cluster')
        state['ray_active'] = False

    trainer = SimpleNamespace(
        _profiler=None, _ray_rollout_mgr=None,
        _actor_wg=SimpleNamespace(stop=lambda: operation('actor')) if actor else None,
        _ref_wg=SimpleNamespace(stop=lambda: operation('ref')) if ref else None,
        _ray_cluster=SimpleNamespace(shutdown=shutdown_cluster),
        _critic_worker=None, _atom_engine=None,
        _ray_vllm_engine=SimpleNamespace(shutdown=lambda: operation('rollout')) if rollout else None,
        _engine=None, _actor_model=None, _ref_model=None, _optimizer=None, _rank=0,
    )
    return trainer, calls


class CleanupOrderTests(unittest.TestCase):
    def test_ray_resources_stop_before_cluster(self):
        trainer, calls = fixture()
        cleanup_method()(trainer)
        self.assertEqual(calls, ['actor', 'ref', 'rollout', 'cluster'])

    def test_cleanup_is_idempotent(self):
        trainer, calls = fixture()
        cleanup = cleanup_method()
        cleanup(trainer)
        before = list(calls)
        cleanup(trainer)
        self.assertEqual(calls, before)
        self.assertNotIn('unwanted_ray_auto_init', calls)

    def test_partial_initialization(self):
        cleanup = cleanup_method()
        for actor, ref, rollout in [(False, False, False), (True, False, False), (False, False, True)]:
            with self.subTest(actor=actor, ref=ref, rollout=rollout):
                trainer, calls = fixture(actor, ref, rollout)
                cleanup(trainer)
                expected = [label for label, enabled in [('actor', actor), ('ref', ref), ('rollout', rollout)] if enabled]
                self.assertEqual(calls, expected + ['cluster'])

    def test_rollout_failure_still_shuts_cluster_down_last(self):
        trainer, calls = fixture(fail_rollout=True)
        cleanup_method()(trainer)
        self.assertEqual(calls, ['actor', 'ref', 'rollout', 'cluster'])
        self.assertIsNone(trainer._ray_cluster)
        self.assertIsNone(trainer._ray_vllm_engine)


if __name__ == '__main__':
    unittest.main()
