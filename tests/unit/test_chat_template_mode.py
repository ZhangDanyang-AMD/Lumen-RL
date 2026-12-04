from types import SimpleNamespace

import pytest

from lumenrl.core.config import PolicyConfig
from lumenrl.trainer.rl_trainer import RLTrainer, _format_chat_prompt


class RecordingTokenizer:
    chat_template = "native"

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return messages[-1]["content"]


def test_default_mode_does_not_override_tokenizer():
    tokenizer = RecordingTokenizer()
    _format_chat_prompt(tokenizer, [{"role": "user", "content": "x"}])
    assert tokenizer.calls[0][1] == {"tokenize": False, "add_generation_prompt": True}
    assert PolicyConfig().enable_thinking is None


@pytest.mark.parametrize("enabled", [False, True])
def test_native_mode_passed_without_changing_messages(enabled):
    tokenizer = RecordingTokenizer()
    messages = [{"role": "user", "content": "x"}]
    _format_chat_prompt(tokenizer, messages, enable_thinking=enabled)
    assert tokenizer.calls[0] == (
        messages,
        {"tokenize": False, "add_generation_prompt": True, "enable_thinking": enabled},
    )


def test_mode_override_refuses_unsupported_template():
    tokenizer = RecordingTokenizer()
    tokenizer.chat_template = None
    with pytest.raises(ValueError, match="native tokenizer chat template"):
        _format_chat_prompt(tokenizer, [], enable_thinking=False)


def test_mode_override_rejects_truthy_string():
    with pytest.raises(TypeError, match="bool or None"):
        _format_chat_prompt(RecordingTokenizer(), [], enable_thinking="false")


@pytest.mark.parametrize("validation", [False, True])
def test_trainer_train_and_validation_share_native_mode(validation):
    trainer = object.__new__(RLTrainer)
    trainer._tokenizer = RecordingTokenizer()
    trainer.config = SimpleNamespace(policy=PolicyConfig(enable_thinking=False))
    row = {"prompt": [{"role": "user", "content": "Find x. Answer:"}], "label": "42"}
    prompt, answer = trainer._extract_prompt_gt(row, ensure_answer_format=validation)
    assert prompt == "Find x. Answer:" and answer == "42"
    assert trainer._tokenizer.calls[0][1]["enable_thinking"] is False
    assert row["prompt"][0]["content"] == "Find x. Answer:"
