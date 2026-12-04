"""CPU tests of actual checkpoint/control methods with JSON I/O and worker stand-ins.

Model shards, Torch serialization and distributed restore are not tested here.
"""
import ast
import json
import logging
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


def methods(file_name, class_name, names):
    path = Path(__file__).parents[1] / 'trainer' / file_name
    cls = next(n for n in ast.parse(path.read_text(encoding='utf-8')).body
               if isinstance(n, ast.ClassDef) and n.name == class_name)
    functions = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(functions) == len(names)
    ns = {'Path': Path, 'Any': object, 'logger': logging.getLogger('cursor-test')}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), ns)
    return ns


class MetadataIO:
    @staticmethod
    def save(state_dict, path, step):
        Path(path).write_text(json.dumps({'state_dict': state_dict, 'step': step}), encoding='utf-8')

    @staticmethod
    def load(path):
        return json.loads(Path(path).read_text(encoding='utf-8'))


class CursorTests(unittest.TestCase):
    def setUp(self):
        parent = Path(__file__).resolve().parent
        self.tmp = tempfile.TemporaryDirectory(prefix='cursor-test-', dir=parent)
        self.root = Path(self.tmp.name)
        self.parent = parent
        self.addCleanup(self.clean_temp)
        self.control = methods('rl_trainer.py', 'RLTrainer', {'_find_latest_ray_checkpoint', '_try_resume_ray_checkpoint'})
        self.save = methods('callbacks.py', 'CheckpointCallback', {'_save_ray_controller_checkpoint'})['_save_ray_controller_checkpoint']
        self.calls = []
        self.trainer = SimpleNamespace(
            _prompt_cursor=42, _resume_step=0,
            config=SimpleNamespace(algorithm=SimpleNamespace(name='dapo'),
                                   checkpointing=SimpleNamespace(resume=True, checkpoint_dir=str(self.root))),
            _actor_wg=SimpleNamespace(execute_all_sync=self.worker_call))
        self.trainer._find_latest_ray_checkpoint = lambda: self.control['_find_latest_ray_checkpoint'](self.trainer)
        self.callback = SimpleNamespace(checkpoint_dir=str(self.root), save_total_limit=2,
                     _prune_old_ray_checkpoints=lambda *args, **kwargs: None, _manager=MetadataIO)
        module = ModuleType('lumenrl.utils.checkpoint')
        module.CheckpointManager = MetadataIO
        self.modules = patch.dict(sys.modules, {'lumenrl.utils.checkpoint': module})
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def clean_temp(self):
        assert self.root.resolve().parent == self.parent
        assert self.root.name.startswith('cursor-test-')
        self.tmp.cleanup()

    def worker_call(self, method_name, *args, **kwargs):
        self.calls.append(method_name)
        return [2, 2] if method_name == 'load_checkpoint' else [True, True]

    def write_meta(self, meta):
        folder = self.root / 'global_step_2'
        (folder / 'actor').mkdir(parents=True, exist_ok=True)
        if meta is not None:
            MetadataIO.save(meta, folder / 'checkpoint_2.pt', 2)

    def resume(self):
        self.control['_try_resume_ray_checkpoint'](self.trainer)

    def test_save_and_restore_actual_dynamic_sampling_cursor(self):
        # Two steps consumed three 14-prompt rounds: cursor is 42, NOT 2*14.
        self.save(self.callback, self.trainer, 2, {})
        payload = MetadataIO.load(self.root / 'global_step_2' / 'checkpoint_2.pt')
        self.assertEqual(payload['state_dict']['controller_state'], {'version': 1, 'prompt_cursor': 42})
        self.trainer._prompt_cursor = 0
        self.resume()
        self.assertEqual(self.trainer._resume_step, 2)
        self.assertEqual(self.trainer._prompt_cursor, 42)

    def test_legacy_metadata_warns_instead_of_inventing_position(self):
        self.write_meta({'step': 2, 'algo': 'dapo'})
        self.trainer._prompt_cursor = 0
        with self.assertLogs('cursor-test', level='WARNING') as capture:
            self.resume()
        self.assertIn('no controller data position', ' '.join(capture.output))
        self.assertEqual(self.trainer._resume_step, 2)
        self.assertEqual(self.trainer._prompt_cursor, 0)

    def test_missing_metadata_file_preserves_legacy_compatibility(self):
        self.write_meta(None)
        with self.assertLogs('cursor-test', level='WARNING'):
            self.resume()
        self.assertEqual(self.trainer._resume_step, 2)
        self.assertEqual(self.trainer._prompt_cursor, 42)

    def test_other_trainer_without_cursor_is_not_given_fake_state(self):
        del self.trainer._prompt_cursor
        self.save(self.callback, self.trainer, 2, {})
        payload = MetadataIO.load(self.root / 'global_step_2' / 'checkpoint_2.pt')
        self.assertNotIn('controller_state', payload['state_dict'])

    def test_invalid_state_rejected_before_loading_workers(self):
        invalid = [None, {}, 42, {'version': 2, 'prompt_cursor': 42},
                   {'version': True, 'prompt_cursor': 42},
                   {'version': 1, 'prompt_cursor': -1},
                   {'version': 1, 'prompt_cursor': True},
                   {'version': 1, 'prompt_cursor': 1.5},
                   {'version': 1, 'prompt_cursor': '42'}]
        for state in invalid:
            with self.subTest(state=state):
                self.write_meta({'step': 2, 'controller_state': state})
                self.calls.clear()
                with self.assertRaises(ValueError):
                    self.resume()
                self.assertNotIn('load_checkpoint', self.calls)

    def test_zero_cursor_is_valid(self):
        self.write_meta({'step': 2, 'controller_state': {'version': 1, 'prompt_cursor': 0}})
        self.resume()
        self.assertEqual(self.trainer._prompt_cursor, 0)


if __name__ == '__main__':
    unittest.main()
