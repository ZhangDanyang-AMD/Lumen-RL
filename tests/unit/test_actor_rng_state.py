"""Actor checkpoints must include Python RNG used by real MXFP4 SR seed selection."""
import ast
import copy
import random
from pathlib import Path

import pytest
import torch
import lumenrl
from lumenrl.utils.rng_state import capture_actor_rng_state, restore_actor_rng_state


@pytest.fixture(autouse=True)
def preserve_process_rng(monkeypatch):
    python_state = random.getstate(); torch_state = torch.get_rng_state()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    yield
    random.setstate(python_state); torch.set_rng_state(torch_state)


def actual_sr_seed_resolver():
    path = Path("/workspace/Lumen/lumen/ops/quantize/ops.py")
    tree = ast.parse(path.read_text())
    fn = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "dual_layout_quant_mxfp4")
    block = next(x for x in fn.body if isinstance(x, ast.If) and ast.unparse(x.test) == "use_sr_row or use_sr_transposed")
    wrapper = ast.parse("def resolve(use_sr_row=True, use_sr_transposed=True, philox_seed=None, philox_offset=None):\n    pass\n").body[0]
    wrapper.body = [copy.deepcopy(block), ast.Return(ast.Tuple(elts=[ast.Name(id="philox_seed",ctx=ast.Load()),ast.Name(id="philox_offset",ctx=ast.Load())],ctx=ast.Load()))]
    scope = {"random": random}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper],type_ignores=[])), str(path), "exec"), scope)
    return scope["resolve"]


def test_checkpoint_roundtrip_replays_actual_sr_seed_draws_and_torch(tmp_path):
    resolver = actual_sr_seed_resolver()
    random.seed(10086); torch.manual_seed(10086)
    captured = capture_actor_rng_state()
    path = tmp_path / "trusted-rng.pt"; torch.save(captured, path)
    expected_seeds = [resolver() for _ in range(8)]; expected_torch = torch.rand(16)
    random.seed(7); torch.manual_seed(7); _ = [resolver() for _ in range(13)]; _ = torch.rand(9)
    restore_actor_rng_state(torch.load(path, weights_only=False))
    assert [resolver() for _ in range(8)] == expected_seeds
    assert torch.equal(torch.rand(16), expected_torch)


def test_torch_only_restore_does_not_restore_sr_python_stream():
    resolver = actual_sr_seed_resolver()
    random.seed(10086); torch.manual_seed(10086)
    state = capture_actor_rng_state(); first = resolver(); _ = resolver()
    torch.set_rng_state(state["cpu"])
    assert resolver() != first
    restore_actor_rng_state(state)
    assert resolver() == first


def test_legacy_checkpoint_preserves_current_python_state_and_warns(caplog):
    torch.manual_seed(1); legacy = {"cpu": torch.get_rng_state(), "cuda": None}
    random.seed(991); before = random.getstate()
    torch.manual_seed(2); restore_actor_rng_state(legacy)
    assert random.getstate() == before
    assert torch.equal(torch.get_rng_state(), legacy["cpu"])
    assert "lacks Python RNG state" in caplog.text


def test_cuda_state_contract_is_preserved(monkeypatch):
    cuda_state = torch.arange(16, dtype=torch.uint8); restored = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: cuda_state.clone())
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state: restored.append(state.clone()))
    snapshot = capture_actor_rng_state(); restore_actor_rng_state(snapshot)
    assert len(restored) == 1 and torch.equal(restored[0], cuda_state)
    assert snapshot["python"] == random.getstate()


def test_both_actor_checkpoint_implementations_use_shared_rng_contract():
    root = Path(lumenrl.__file__).parent
    for relative in ("workers/actor_worker.py", "engine/training/actor_worker.py"):
        tree = ast.parse((root / relative).read_text())
        cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "LumenActorWorker")
        methods = {x.name:x for x in cls.body if isinstance(x, ast.FunctionDef)}
        save_names = {n.func.id for n in ast.walk(methods["save_checkpoint"]) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        load_names = {n.func.id for n in ast.walk(methods["load_checkpoint"]) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        assert "capture_actor_rng_state" in save_names
        assert "restore_actor_rng_state" in load_names
