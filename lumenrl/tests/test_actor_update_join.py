"""The actor-update join must bound itself and name the stuck worker.

An FSDP update is collective, so ``ray.get`` on the whole list hangs with no
attribution when one rank stalls. These tests pin the bounded version.
"""

import sys

import pytest

from lumenrl.trainer.rl_trainer import _await_actor_updates


class _Ref:
    def __init__(self, name, value=None):
        self.name = name
        self.value = value

    def __repr__(self):
        return f"Ref({self.name})"


class _FakeRay:
    def __init__(self, stalled=None):
        self._stalled = stalled

    def wait(self, handles, num_returns=1, timeout=None):
        ready = [handle for handle in handles if handle is not self._stalled]
        if not ready:
            return [], list(handles)
        return [ready[0]], [h for h in handles if h is not ready[0]]

    def get(self, handle):
        return {"worker": handle.name}


def test_values_come_back_in_worker_order(monkeypatch):
    refs = [_Ref("w0"), _Ref("w1"), _Ref("w2")]
    monkeypatch.setitem(sys.modules, "ray", _FakeRay())

    outputs = _await_actor_updates(refs, timeout_s=5.0)

    assert outputs == [{"worker": "w0"}, {"worker": "w1"}, {"worker": "w2"}]


def test_the_stalled_worker_is_named(monkeypatch):
    refs = [_Ref("w0"), _Ref("w1"), _Ref("w2")]
    monkeypatch.setitem(sys.modules, "ray", _FakeRay(stalled=refs[2]))

    with pytest.raises(TimeoutError) as excinfo:
        _await_actor_updates(refs, timeout_s=0.05)

    message = str(excinfo.value)
    assert "[2]" in message
    assert "collective" in message


def test_an_empty_dispatch_is_a_noop(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", _FakeRay())
    assert _await_actor_updates([], timeout_s=1.0) == []
