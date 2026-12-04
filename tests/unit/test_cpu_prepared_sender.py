"""CPU wire mode must never access producer GPU execution or allocator APIs."""
import asyncio
from types import SimpleNamespace

import pytest
import torch

from lumenrl.engine.inference import bucketed_weight_transfer as transfer


def run_sender(monkeypatch, cpu_only, weights):
    events = []; captured = []
    sender = transfer.BucketedWeightSender("inproc://cpu-prepared-test", bucket_size_mb=1,
                                           use_shm=True, cpu_only_source=cpu_only, double_buffer=False)
    class Socket:
        def send_pyobj(self, meta):
            captured.append((meta, sender.buffer.clone()))
        def recv(self):
            return b""
        def close(self):
            events.append("socket_closed")
    class OwnedSegment:
        def close(self): events.append("segment_closed")
        def unlink(self): events.append("own_segment_unlinked")
    sender._init_socket = lambda: setattr(sender, "socket", Socket())
    def initialize():
        sender.buffer = torch.empty(128, dtype=torch.uint8)
        sender.shm = OwnedSegment()
    sender._init_buffer = initialize
    def gpu_call(name):
        def call(*args, **kwargs):
            if cpu_only: raise AssertionError("Unexpected producer GPU call: " + name)
            events.append(name)
        return call
    monkeypatch.setattr(transfer, "_sync", gpu_call("sync"))
    monkeypatch.setattr(torch.cuda, "ipc_collect", gpu_call("ipc_collect"))
    monkeypatch.setattr(torch.cuda, "empty_cache", gpu_call("empty_cache"))
    asyncio.run(sender.async_send_weights(weights))
    return sender, captured, events


def test_cpu_only_sender_has_no_gpu_calls_and_preserves_bytes(monkeypatch):
    weight = torch.arange(12, dtype=torch.bfloat16)
    sender, captured, events = run_sender(monkeypatch, True, [("w", weight)])
    assert torch.equal(captured[0][1][:weight.nbytes], weight.view(torch.uint8))
    assert events == ["socket_closed", "segment_closed", "own_segment_unlinked"]
    assert sender.buffer is None and sender.shm is None


def test_legacy_sender_still_synchronizes_and_cleans_gpu(monkeypatch):
    _, _, events = run_sender(monkeypatch, False, [("w", torch.ones(8))])
    assert "sync" in events and "ipc_collect" in events and "empty_cache" in events


def test_cpu_only_rejects_gpu_source_before_contiguous_or_copy(monkeypatch):
    fake_gpu = SimpleNamespace(device=torch.device("cuda", 0))
    with pytest.raises(ValueError, match="non-CPU"):
        run_sender(monkeypatch, True, [("w", fake_gpu)])


def test_cpu_only_rejects_cuda_ipc_transport():
    with pytest.raises(ValueError, match="SHM"):
        transfer.BucketedWeightSender("inproc://invalid", use_shm=False, cpu_only_source=True)
