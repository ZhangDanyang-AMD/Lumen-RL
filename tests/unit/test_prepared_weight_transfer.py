"""Owned snapshot and phase-order contracts for opt-in SHM preparation."""
from types import SimpleNamespace

import pytest
import torch

from lumenrl.core.config import WeightSyncConfig
from lumenrl.engine.inference.prepared_weight_transfer import prepare_weight_transfer
from lumenrl.trainer import rl_trainer


def prepare(entries, **kwargs):
    return prepare_weight_transfer(
        entries, version=kwargs.pop("version", 10), scheduler_epoch=kwargs.pop("epoch", 9),
        keep_fp32=kwargs.pop("keep_fp32", False), max_bytes=kwargs.pop("max_bytes", 1 << 20),
        available_bytes=kwargs.pop("available_bytes", None),
        synchronize=kwargs.pop("synchronize", lambda: None), **kwargs,
    )


def test_wire_dtype_reference_master_identity_and_buffers():
    master = torch.nn.Parameter(torch.tensor([1.003, -2.007, 4.125], dtype=torch.float32))
    integer = torch.tensor([1, 3, 7], dtype=torch.int64)
    boolean = torch.tensor([True, False])
    double = torch.tensor([1.25], dtype=torch.float64)
    original = master.detach().clone()
    stamp = (id(master), master.data_ptr(), master._version)
    completed = []
    snapshot = prepare([("weight", master), ("index", integer), ("mask", boolean), ("double", double)],
                       synchronize=lambda: completed.append(True))
    values = dict(snapshot.weights)
    assert completed == [True]
    torch.testing.assert_close(values["weight"], original.to(torch.bfloat16), rtol=0, atol=0)
    assert values["index"].dtype == torch.int64 and values["mask"].dtype == torch.bool
    assert values["double"].dtype == torch.float64
    assert torch.equal(values["index"], integer) and torch.equal(values["mask"], boolean)
    assert (id(master), master.data_ptr(), master._version) == stamp
    assert torch.equal(master, original) and not values["weight"].requires_grad
    assert values["index"].data_ptr() != integer.data_ptr()
    snapshot.validate(10, 9)


def test_owned_cpu_stage_preserves_wire_and_source_guards():
    source = torch.nn.Parameter(torch.arange(8, dtype=torch.float32))
    snapshot = prepare([("w", source), ("mask", torch.tensor([True, False]))])
    original = {name: tensor.clone() for name, tensor in snapshot.weights}
    pointers = {name: tensor.data_ptr() for name, tensor in snapshot.weights}
    snapshot.stage_on_cpu()
    assert snapshot.cpu_only and all(t.device.type == "cpu" for _, t in snapshot.weights)
    for name, tensor in snapshot.weights:
        assert torch.equal(tensor, original[name]) and tensor.data_ptr() != pointers[name]
    snapshot.validate(10, 9)
    snapshot.stage_on_cpu()  # idempotent
    snapshot.release()
    with pytest.raises(RuntimeError, match="released"):
        snapshot.stage_on_cpu()


def test_tied_names_and_fp32_override_preserve_values():
    weight = torch.nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3))
    snapshot = prepare([("first", weight), ("tied", weight)], keep_fp32=True)
    assert [name for name, _ in snapshot.weights] == ["first", "tied"]
    for _, tensor in snapshot.weights:
        assert tensor.dtype == torch.float32 and tensor.data_ptr() != weight.data_ptr()
        torch.testing.assert_close(tensor, weight, rtol=0, atol=0)


@pytest.mark.parametrize("version,epoch", [(11, 9), (10, 10)])
def test_stale_version_or_optimizer_epoch_rejected(version, epoch):
    snapshot = prepare([("w", torch.ones(3))])
    with pytest.raises(RuntimeError, match="stale"):
        snapshot.validate(version, epoch)


def test_source_mutation_rejected_and_release_is_idempotent():
    source = torch.nn.Parameter(torch.ones(3))
    snapshot = prepare([("w", source)])
    with torch.no_grad():
        source.add_(1)
    with pytest.raises(RuntimeError, match="changed"):
        snapshot.validate(10, 9)
    snapshot.release()
    snapshot.release()
    assert not snapshot.weights and not snapshot.sources
    with pytest.raises(RuntimeError, match="released"):
        snapshot.validate(10, 9)


@pytest.mark.parametrize("kwargs,error", [
    ({"max_bytes": 1}, ValueError), ({"available_bytes": 1}, RuntimeError),
    ({"max_bytes": 0}, ValueError), ({"version": True}, ValueError),
])
def test_memory_and_version_preflight_before_synchronization(kwargs, error):
    calls = []
    with pytest.raises(error):
        prepare([("w", torch.ones(16))], synchronize=lambda: calls.append(True), **kwargs)
    assert not calls


def test_duplicate_names_rejected_before_work():
    with pytest.raises(ValueError, match="uniquely"):
        prepare([("w", torch.ones(1)), ("w", torch.ones(1))])


def test_completion_error_identity_and_master_values_preserved():
    source = torch.nn.Parameter(torch.ones(4))
    error = RuntimeError("producer stream failure")
    def fail():
        raise error
    with pytest.raises(RuntimeError) as caught:
        prepare([("w", source)], synchronize=fail)
    assert caught.value is error and torch.equal(source, torch.ones(4))


def test_default_config_is_opt_in_and_limits_are_typed():
    assert WeightSyncConfig().materialize_before_transfer is False
    with pytest.raises(ValueError):
        WeightSyncConfig(materialize_before_transfer="yes")
    with pytest.raises(ValueError):
        WeightSyncConfig(materialize_max_bytes=0)
    with pytest.raises(ValueError):
        WeightSyncConfig(materialize_on_cpu=True)
    assert WeightSyncConfig(materialize_before_transfer=True, materialize_on_cpu=True).materialize_on_cpu


class FakeGroup:
    def __init__(self, events):
        self.events = events
    def execute_all_async(self, method, **kwargs):
        self.events.append((method, kwargs))
        return [method + "0", method + "1"]


class FakeRemote:
    def __init__(self, events, prepared):
        self.events, self.prepared = events, prepared
    def remote(self, *args):
        assert self.prepared[0], "Receiver started before all actor preparations completed"
        self.events.append(("receiver", args))
        return "receiver" + str(len(self.events))


def layout_result():
    return {"version": 10, "scheduler_epoch": 9, "layout": [("w", (4, 4), "torch.bfloat16")]}


def test_all_preparations_finish_before_receivers_and_cached_send(monkeypatch):
    events = []; ready = [False]
    def join(refs, send_set, timeout):
        assert timeout <= 600
        if refs[0].startswith("prepare_weight_transfer"):
            ready[0] = True; events.append(("all_prepared", None))
            return [layout_result(), layout_result()], []
        return [], []
    monkeypatch.setattr(rl_trainer, "_join_weight_sync_handles", join)
    servers = [SimpleNamespace(update_weights_from_ipc=FakeRemote(events, ready)) for _ in range(2)]
    rl_trainer._run_prepared_weight_sync(FakeGroup(events), servers, version=10, bucket_mb=512,
                                         max_bytes=1 << 20, timeout_s=600)
    labels = [x[0] for x in events]
    assert labels == ["prepare_weight_transfer", "all_prepared", "receiver", "receiver",
                      "update_weights_ipc_send", "clear_prepared_weight_transfer"]
    send = next(kwargs for method, kwargs in events if method == "update_weights_ipc_send")
    assert send == dict(bucket_size_mb=512, use_shm=True, version=10, use_prepared=True)


def test_all_cpu_staging_finishes_before_any_receiver(monkeypatch):
    events = []; ready = [False]
    def join(refs, send_set, timeout):
        if refs[0].startswith("prepare_weight_transfer"):
            events.append(("gpu_complete", None))
            return [layout_result(), layout_result()], []
        if refs[0].startswith("stage_prepared_weight_transfer_cpu"):
            ready[0] = True; events.append(("cpu_complete", None))
            return [{**layout_result(), "cpu_only": True} for _ in range(2)], []
        return [], []
    monkeypatch.setattr(rl_trainer, "_join_weight_sync_handles", join)
    server = SimpleNamespace(update_weights_from_ipc=FakeRemote(events, ready))
    rl_trainer._run_prepared_weight_sync(FakeGroup(events), [server], version=10, bucket_mb=512,
                                         max_bytes=1024, timeout_s=600, on_cpu=True)
    assert [x[0] for x in events] == ["prepare_weight_transfer", "gpu_complete",
        "stage_prepared_weight_transfer_cpu", "cpu_complete", "receiver",
        "update_weights_ipc_send", "clear_prepared_weight_transfer"]


def test_host_staging_failure_never_starts_receiver(monkeypatch):
    events = []; error = RuntimeError("host staging failed")
    def join(refs, *args):
        if refs[0].startswith("prepare_weight_transfer"):
            return [layout_result(), layout_result()], []
        if refs[0].startswith("stage_prepared_weight_transfer_cpu"):
            raise error
        return [], []
    monkeypatch.setattr(rl_trainer, "_join_weight_sync_handles", join)
    with pytest.raises(RuntimeError) as caught:
        rl_trainer._run_prepared_weight_sync(FakeGroup(events), [], version=10, bucket_mb=512,
                                             max_bytes=1024, timeout_s=600, on_cpu=True)
    assert caught.value is error and not any(x[0] == "receiver" for x in events)
    assert events[-1][0] == "clear_prepared_weight_transfer"


def test_preparation_failure_never_starts_receiver_and_cleanup_runs(monkeypatch):
    events = []; error = RuntimeError("rank preparation failed")
    def join(refs, *args):
        if refs[0].startswith("prepare_weight_transfer"):
            raise error
        return [], []
    monkeypatch.setattr(rl_trainer, "_join_weight_sync_handles", join)
    servers = [SimpleNamespace(update_weights_from_ipc=FakeRemote(events, [False]))]
    with pytest.raises(RuntimeError) as caught:
        rl_trainer._run_prepared_weight_sync(FakeGroup(events), servers, version=10, bucket_mb=512,
                                             max_bytes=1024, timeout_s=600)
    assert caught.value is error
    assert [x[0] for x in events] == ["prepare_weight_transfer", "clear_prepared_weight_transfer"]


def test_cleanup_failure_does_not_replace_original_error(monkeypatch):
    error = RuntimeError("original producer failure")
    def join(refs, *args):
        if refs[0].startswith("prepare_weight_transfer"):
            raise error
        raise TimeoutError("cleanup still queued behind failed actor")
    monkeypatch.setattr(rl_trainer, "_join_weight_sync_handles", join)
    with pytest.raises(RuntimeError) as caught:
        rl_trainer._run_prepared_weight_sync(FakeGroup([]), [], version=10, bucket_mb=512,
                                             max_bytes=1024, timeout_s=600)
    assert caught.value is error


def test_inconsistent_layout_never_starts_receiver(monkeypatch):
    events = []
    def join(refs, *args):
        if refs[0].startswith("prepare_weight_transfer"):
            bad = layout_result(); bad["layout"] = [("other", (4, 4), "torch.bfloat16")]
            return [layout_result(), bad], []
        return [], []
    monkeypatch.setattr(rl_trainer, "_join_weight_sync_handles", join)
    with pytest.raises(RuntimeError, match="disagree"):
        rl_trainer._run_prepared_weight_sync(FakeGroup(events), [], version=10, bucket_mb=512,
                                             max_bytes=1024, timeout_s=600)
    assert [x[0] for x in events] == ["prepare_weight_transfer", "clear_prepared_weight_transfer"]


def test_cpu_stage_uses_same_deadline(monkeypatch):
    ticks = iter([0.0, 10.0, 100.0, 200.0, 250.0, 590.0])
    monkeypatch.setattr(rl_trainer, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    budgets = []
    def join(refs, send_set, timeout):
        budgets.append(timeout)
        if refs[0].startswith("prepare_weight_transfer"):
            return [layout_result(), layout_result()], []
        if refs[0].startswith("stage_prepared_weight_transfer_cpu"):
            return [{**layout_result(), "cpu_only": True} for _ in range(2)], []
        return [], []
    monkeypatch.setattr(rl_trainer, "_join_weight_sync_handles", join)
    rl_trainer._run_prepared_weight_sync(FakeGroup([]), [], version=10, bucket_mb=512,
                                         max_bytes=1024, timeout_s=600, on_cpu=True)
    assert budgets == [590.0, 500.0, 350.0, 5.0]


def test_budget_is_shared_not_restarted_between_phases(monkeypatch):
    ticks = iter([0.0, 10.0, 400.0, 450.0, 590.0])
    monkeypatch.setattr(rl_trainer, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    budgets = []
    def join(refs, send_set, timeout):
        budgets.append(timeout)
        if refs[0].startswith("prepare_weight_transfer"):
            return [layout_result(), layout_result()], []
        return [], []
    monkeypatch.setattr(rl_trainer, "_join_weight_sync_handles", join)
    rl_trainer._run_prepared_weight_sync(FakeGroup([]), [], version=10, bucket_mb=512,
                                         max_bytes=1024, timeout_s=600)
    assert budgets == [590.0, 150.0, 5.0]
