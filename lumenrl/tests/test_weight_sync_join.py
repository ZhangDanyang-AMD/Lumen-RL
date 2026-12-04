"""The weight-sync join must bound itself and name the side that stalled.

A receiver that dies leaves its ZMQ peer parked in ``recv()``, so the failure
mode of an unbounded join is a silent hang with no attribution. These tests pin
the bounded version: correct partitioning when everything returns, and an error
that says whether senders or receivers are outstanding.
"""

import sys

import pytest

from lumenrl.trainer.rl_trainer import _join_weight_sync_handles


class _FakeRay:
    """Minimal ``ray`` stand-in: every handle is ready except the stalled one."""

    def __init__(self, results, stalled=None):
        self._results = results
        self._stalled = stalled

    def wait(self, pending, num_returns=1, timeout=None):
        ready = [handle for handle in pending if handle != self._stalled]
        if not ready:
            return [], list(pending)
        return [ready[0]], [handle for handle in pending if handle != ready[0]]

    def get(self, handle):
        return self._results[handle]


def test_results_are_split_by_side(monkeypatch):
    results = {
        "send_a": {"sender_setup_s": 0.1},
        "send_b": {"sender_setup_s": 0.2},
        "recv_a": [{"total_s": 1.0}, {"note": "ignored"}],
        "recv_b": [{"total_s": 2.0}],
    }
    monkeypatch.setitem(sys.modules, "ray", _FakeRay(results))

    send, recv = _join_weight_sync_handles(
        list(results), {"send_a", "send_b"}, timeout_s=5.0
    )

    assert send == [{"sender_setup_s": 0.1}, {"sender_setup_s": 0.2}]
    assert recv == [{"total_s": 1.0}, {"total_s": 2.0}]


def test_a_lost_receiver_is_named(monkeypatch):
    results = {"send_a": {"sender_setup_s": 0.1}, "recv_a": [{"total_s": 1.0}]}
    monkeypatch.setitem(sys.modules, "ray", _FakeRay(results, stalled="recv_a"))

    with pytest.raises(TimeoutError) as excinfo:
        _join_weight_sync_handles(list(results), {"send_a"}, timeout_s=0.05)

    message = str(excinfo.value)
    assert "1 receiver(s)" in message
    assert "0 sender(s)" in message


def test_a_lost_sender_is_named(monkeypatch):
    results = {"send_a": {"sender_setup_s": 0.1}, "recv_a": [{"total_s": 1.0}]}
    monkeypatch.setitem(sys.modules, "ray", _FakeRay(results, stalled="send_a"))

    with pytest.raises(TimeoutError) as excinfo:
        _join_weight_sync_handles(list(results), {"send_a"}, timeout_s=0.05)

    assert "1 sender(s)" in str(excinfo.value)


def test_nothing_pending_is_a_noop(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", _FakeRay({}))
    assert _join_weight_sync_handles([], set(), timeout_s=1.0) == ([], [])
