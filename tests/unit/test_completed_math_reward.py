from types import SimpleNamespace

import pytest
import torch

from lumenrl.core.config import LumenRLConfig, RewardConfig
from lumenrl.core.protocol import DataProto
from lumenrl.rewards.math_reward import compute_math_reward, dapo_math_reward
from lumenrl.trainer.rl_trainer import RLTrainer


def test_default_reward_behavior_is_preserved():
    rewards, _ = compute_math_reward(["Answer: 42"], ["42"])
    assert rewards.tolist() == [1.0]


@pytest.mark.parametrize(
    "response,completed,expected",
    [
        ("Answer: 42", True, 1.0),
        ("Answer: 43", True, -1.0),
        ("Answer: 42", False, -1.0),
        ("<think>Answer: 42", True, -1.0),
        ("<think>Answer: 42\n</think>Still explaining.", True, -1.0),
        ("<think>Answer: 42\n</think>Answer: 43", True, -1.0),
        ("<think>wrong\n</think>Answer: 42", True, 1.0),
    ],
)
def test_completed_final_truth(response, completed, expected):
    rewards, _ = compute_math_reward([response], ["42"], completed=[completed], final_only=True)
    assert rewards.tolist() == [expected]


def test_final_only_requires_explicit_aligned_boolean_completion():
    with pytest.raises(ValueError, match="explicit completion"):
        compute_math_reward(["Answer: 42"], ["42"], final_only=True)
    with pytest.raises(ValueError, match="align"):
        compute_math_reward(["Answer: 42"], ["42"], completed=[])
    with pytest.raises(TypeError, match="booleans"):
        compute_math_reward(["Answer: 42"], ["42"], completed=[1])


def test_dataproto_completion_and_texts_survive_row_reordering():
    batch = DataProto(
        tensors={"response_completed": torch.tensor([True, False, True])},
        ragged={"responses": ["Answer: 43", "Answer: 42", r"\text{Answer: } 42"],
                "ground_truths": ["42", "42", "42"]},
        meta={"final_only": True},
    )
    selected = batch.select_idxs([2, 0, 1])
    assert dapo_math_reward(batch=selected).tolist() == [1.0, -1.0, -1.0]


def test_dataproto_missing_or_invalid_completion_fails_closed():
    batch = DataProto(meta={"responses": ["Answer: 42"], "ground_truths": ["42"], "final_only": True})
    with pytest.raises(ValueError, match="explicit completion"):
        dapo_math_reward(batch=batch)
    batch.tensors["response_completed"] = torch.tensor([1])
    with pytest.raises(TypeError, match="bool tensor"):
        dapo_math_reward(batch=batch)


def test_strict_config_requires_explicit_eos_ids():
    with pytest.raises(ValueError, match="EOS token ids"):
        RewardConfig(require_completed_final=True)
    with pytest.raises(ValueError, match="nonnegative integers"):
        RewardConfig(completion_eos_token_ids=[True])


def test_trainer_termination_uses_last_real_token_only():
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(reward=RewardConfig(require_completed_final=True, completion_eos_token_ids=[151645, 151643]))
    rows = [torch.tensor([42, 151645]), torch.tensor([151645, 42]), torch.tensor([], dtype=torch.long), torch.tensor([42, 151643])]
    assert trainer._math_reward_options(rows) == {"completed": [True, False, False, True], "final_only": True}
    trainer.config = SimpleNamespace(reward=RewardConfig())
    assert trainer._math_reward_options(rows) == {}


def test_validation_unpads_30_times8_and_keeps_terminal_semantics(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    trainer = object.__new__(RLTrainer)
    config = LumenRLConfig()
    config.policy.enable_thinking = False
    config.reward = RewardConfig(require_completed_final=True, completion_eos_token_ids=[151645, 151643])
    config.eval.num_samples = 0
    config.eval.num_generations = 8
    config.eval.temperature = .6
    config.eval.top_p = .95
    config.eval.top_k = 20
    config.val_batch_size = 0
    trainer.config = config
    trainer.global_step = 4
    trainer._rank = 0
    trainer._device = torch.device("cpu")
    trainer._is_distributed = False
    trainer._use_vllm = False
    trainer._actor_wg = SimpleNamespace(num_workers=7)
    sleeps = []
    trainer._ray_vllm_engine = SimpleNamespace(sleep=lambda: sleeps.append(True))

    class Tokenizer:
        chat_template = "native"
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
            assert enable_thinking is False
            return messages[0]["content"]
        def decode(self, ids, skip_special_tokens):
            return "Answer: 42"

    trainer._tokenizer = Tokenizer()
    trainer._val_dataset = [{"prompt": [{"role": "user", "content": f"Question {i}. Answer:"}], "label": "42"} for i in range(30)]
    def rollout(prompts, num_generations, sampling_params):
        assert len(prompts) == 35 and num_generations == 8
        assert sampling_params["temperature"] == .6 and sampling_params["top_p"] == .95 and sampling_params["top_k"] == 20
        complete = torch.tensor([99, 10, 151645])
        capped = torch.tensor([0, 99, 10])
        sequences = torch.stack([complete if i % 8 < 4 else capped for i in range(280)])
        mask = torch.stack([torch.tensor([1, 1, 1]) if i % 8 < 4 else torch.tensor([0, 1, 1]) for i in range(280)])
        return sequences, mask, [1] * 280, None, {}
    trainer._rollout_with_ray_vllm = rollout
    result = trainer.run_validation()
    assert result["val/num_samples"] == 240
    assert result["val-core/acc/mean@8"] == .5
    assert result["val/response_length_mean"] == 1.5
    assert len(trainer._last_val_generations) == 240 and sleeps == [True]
