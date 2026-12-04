"""Exercise actual validation control flow with CPU rollout/scorer stand-ins."""

import ast
import copy
import importlib.util
import logging
import os
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(os.environ.get("ALIGN_LUMENRL_ROOT", Path(__file__).resolve().parents[2]))
TOOL = ROOT / "examples/DAPO/configure_validation_mean1.py"
spec = importlib.util.spec_from_file_location("mean1_config", TOOL)
config_tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config_tool)


def validation_class():
    source = ROOT / "lumenrl/trainer/rl_trainer.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    trainer = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RLTrainer"
    )
    methods = [
        copy.deepcopy(n)
        for n in trainer.body
        if isinstance(n, ast.FunctionDef)
        and n.name in {"run_validation", "_build_response_mask"}
    ]
    helper = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_response_token_ids"
    )
    cls = ast.ClassDef(
        name="ValidationHarness", bases=[], keywords=[], body=methods, decorator_list=[]
    )
    module = ast.fix_missing_locations(ast.Module(body=[helper, cls], type_ignores=[]))
    env = {"torch": torch, "logger": logging.getLogger(__name__)}
    # Execute only named repository methods, avoiding GPU/Ray module initialization.
    exec(compile(module, str(source), "exec"), env)  # noqa: S102
    return env["ValidationHarness"]


class MeanOneTests(unittest.TestCase):
    def recipe(self, n=8):
        return {
            "val_steps": 5,
            "val_dataset": "/data/aime.jsonl",
            "algorithm": {"dapo": {"num_generations": 8}},
            "policy": {"learning_rate": 1e-6, "temperature": 1.0},
            "eval": {
                "enabled": False,
                "num_generations": n,
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
            },
        }

    def test_only_eval_count_changes_and_input_is_unchanged(self):
        original = self.recipe()
        before = copy.deepcopy(original)
        candidate = config_tool.configure_mean1(original)
        expected = copy.deepcopy(before)
        expected["eval"]["num_generations"] = 1
        self.assertEqual(candidate, expected)
        self.assertEqual(original, before)
        self.assertEqual(candidate["algorithm"]["dapo"]["num_generations"], 8)

    def test_mean1_is_idempotent_and_invalid_protocol_rejected(self):
        self.assertEqual(config_tool.configure_mean1(self.recipe(1)), self.recipe(1))
        for key, value in [("val_steps", 0), ("val_dataset", None)]:
            config = self.recipe()
            config[key] = value
            with self.assertRaises(ValueError):
                config_tool.configure_mean1(config)
        config = self.recipe()
        config["eval"]["enabled"] = True
        with self.assertRaises(ValueError):
            config_tool.configure_mean1(config)

    def check_runtime(self, n):
        harness = validation_class()()
        harness.config = SimpleNamespace(
            eval=SimpleNamespace(num_samples=0, num_generations=n),
            val_batch_size=0,
            logger=SimpleNamespace(num_val_samples_to_print=0),
        )
        harness._val_dataset = list(range(30))
        harness._rank = 0
        harness.global_step = 4
        harness._actor_wg = SimpleNamespace(num_workers=4)
        sleeps, calls, score_counts = [], [], []
        harness._ray_vllm_engine = SimpleNamespace(sleep=lambda: sleeps.append(True))
        harness._use_vllm = False
        harness._is_distributed = False
        harness._extract_prompt_gt = lambda sample, **kw: (str(sample), str(sample))
        harness._ray_eval_sampling_params = lambda: {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
        }
        harness._math_reward_options = lambda rows: {}
        harness._tokenizer = SimpleNamespace(
            decode=lambda ids, **kw: str(int(ids[0]) - 10)
        )

        def rollout(prompts, num_generations, sampling_params):
            calls.append((list(prompts), num_generations, sampling_params))
            rows = [
                [1, int(prompt) + 10, 2]
                for prompt in prompts
                for _ in range(num_generations)
            ]
            seq = torch.tensor(rows)
            return seq, torch.ones_like(seq), [1] * len(rows), None, None

        harness._rollout_with_ray_vllm = rollout
        reward_module = ModuleType("lumenrl.rewards.math_reward")

        def score(responses, truths, **kw):
            self.assertEqual(responses, truths)
            score_counts.append(len(responses))
            return torch.ones(len(responses)), [{"acc": True} for _ in responses]

        reward_module.compute_math_reward = score
        with (
            patch.dict(sys.modules, {"lumenrl.rewards.math_reward": reward_module}),
            patch.object(torch.cuda, "is_available", return_value=False),
        ):
            metrics = harness.run_validation()
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            len(calls[0][0]), 32
        )  # Native DP padding is removed from scoring.
        self.assertEqual(calls[0][1], n)
        self.assertEqual(calls[0][2]["temperature"], 0.6)
        self.assertEqual(score_counts, [30 * n])
        self.assertEqual(metrics["val/num_samples"], 30 * n)
        self.assertEqual(metrics[f"val-core/math_dapo/acc/mean@{n}"], 1.0)
        self.assertNotIn(f"val-core/math_dapo/acc/mean@{8 if n == 1 else 1}", metrics)
        self.assertEqual(len(harness._last_val_generations), 30 * n)
        self.assertEqual(sleeps, [True])

    def test_actual_training_loop_keeps_five_step_cadence(self):
        source = ast.parse(
            (ROOT / "lumenrl/trainer/rl_trainer.py").read_text(encoding="utf-8")
        )
        conditions = [
            n.test
            for n in ast.walk(source)
            if isinstance(n, ast.If)
            and ast.unparse(n.test) == "val_steps > 0 and (step + 1) % val_steps == 0"
        ]
        self.assertEqual(len(conditions), 2)
        for condition in conditions:
            code = compile(ast.Expression(condition), "validation_cadence", "eval")
            due = [
                step + 1
                for step in range(15)
                if eval(code, {"val_steps": 5, "step": step})
            ]
            self.assertEqual(due, [5, 10, 15])

    def test_actual_runtime_generates_and_scores_mean1(self):
        self.check_runtime(1)

    def test_legacy_mean8_is_not_renamed(self):
        self.check_runtime(8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
