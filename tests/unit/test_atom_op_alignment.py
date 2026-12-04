"""CPU capability mocks and opt-in real GPU tests for the Qwen3 adapter.

GPU execution is explicit: LUMENRL_TEST_ATOM_ALIGNMENT_GPU=1 pytest ... -k gpu.
CPU mocks validate adapter structure and gradient routing, not GPU accuracy.
"""

import copy
import importlib.util
import os
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location(
    "atom_op_alignment_under_test",
    Path(__file__).parents[2] / "lumenrl/engine/training/atom_op_alignment.py",
)
ops = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ops)


def _model(device="cpu"):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, head_dim=128,
                        vocab_size=256, max_position_embeddings=64,
                        attention_dropout=0.0, hidden_act="silu", attention_bias=False)
    config._attn_implementation = "sdpa"
    return Qwen3ForCausalLM(config).to(device=device, dtype=torch.bfloat16)


def _rotate(x, cos, sin, positions):
    c, s = cos[positions][:, None], sin[positions][:, None]
    c, s = torch.cat((c, c), -1), torch.cat((s, s), -1)
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), -1)
    return (x.float() * c + rotated.float() * s).to(x.dtype)


@pytest.fixture
def capabilities(monkeypatch):
    calls = []

    def norm(x, w, eps, **kwargs):
        assert kwargs == {"use_model_sensitive_rmsnorm": 1}
        calls.append("norm")
        return ops._norm_reference(x, w, eps)

    def norm_add(out, x, r, residual_out, w, eps, **kwargs):
        calls.append("norm_add")
        assert kwargs == {"use_model_sensitive_rmsnorm": 1}
        residual_out.copy_(x + r)
        out.copy_(ops._norm_reference(residual_out, w, eps))

    def silu(out, packed):
        calls.append("silu")
        out.copy_(ops._silu_reference(packed))

    def rope(q, k, c, s, positions, style, reuse, nope):
        assert (style, reuse, nope) == (0, True, False)
        calls.append("rope")
        return _rotate(q, c, s, positions), _rotate(k, c, s, positions)

    def rope_bwd(dq, dk, c, s, positions, style, reuse, nope):
        calls.append("rope_bwd")
        return _rotate(dq, c, -s, positions), _rotate(dk, c, -s, positions)

    def quantize(w, **kwargs):
        assert not torch.is_grad_enabled()
        assert kwargs == {"block_size": 32, "use_sr": False, "shuffle_data": False}
        calls.append(("quantize", w.detach().clone()))
        return w.detach().clone(), w.new_ones(1)

    def qkv(x, qw, kw, vw, packed, scale, **kwargs):
        assert torch.equal(packed, torch.cat((qw, kw, vw)))
        calls.append("qkv")
        return torch.nn.functional.linear(x, torch.cat((qw, kw, vw)))

    def gate_up(x, gw, uw, packed, scale, **kwargs):
        assert torch.equal(packed, torch.cat((gw, uw)))
        calls.append("gate_up")
        return torch.nn.functional.linear(x, torch.cat((gw, uw)))

    def linear(x, w, **kwargs):
        assert torch.equal(kwargs["fp8_weight_cache"], w)
        calls.append("linear")
        return torch.nn.functional.linear(x, w)

    def gemm(x, w):
        calls.append(("gemm", tuple(w.shape)))
        return torch.nn.functional.linear(x, w)

    caps = SimpleNamespace(norm=norm, norm_add=norm_add, silu=silu, rope_fwd=rope,
                           rope_bwd=rope_bwd, quantize=quantize, qkv=qkv,
                           gate_up=gate_up, linear=linear, gemm=gemm)
    monkeypatch.setattr(ops, "_probe_capabilities", lambda mx, cb: caps)
    monkeypatch.setattr(ops, "_require_packed_attention", lambda: None)
    import transformers.modeling_utils as modeling_utils

    actual_registry = modeling_utils.ALL_ATTENTION_FUNCTIONS
    original_get_interface = actual_registry.get_interface

    def get_interface(name, default):
        # The actual frozen Transformers API requires BOTH positional args.
        return original_get_interface(name, default)

    monkeypatch.setattr(actual_registry, "get_interface", get_interface)
    return caps, calls


@pytest.mark.parametrize("mxfp4", [False, True])
@pytest.mark.parametrize("positions_mode", ["batch", "broadcast"])
def test_model_parameter_identity_state_dict_and_gradients(capabilities, mxfp4, positions_mode):
    model = _model()
    parameters = dict(model.named_parameters())
    state = copy.deepcopy(model.state_dict())
    original_forward = type(model.model.layers[0].self_attn).forward
    handle = ops.install_atom_op_alignment(model, mxfp4)
    assert dict(model.named_parameters()).keys() == parameters.keys()
    assert all(dict(model.named_parameters())[name] is p for name, p in parameters.items())
    assert model.state_dict().keys() == state.keys()
    assert type(model.model.layers[0].self_attn).forward is original_forward
    for name, value in state.items():
        assert torch.equal(model.state_dict()[name], value)
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    positions = torch.tensor([[0, 1, 0, 1], [4, 5, 6, 7]]) if positions_mode == "batch" else None
    out = model(ids, position_ids=positions, use_cache=False).logits
    out.float().square().mean().backward()
    for name, p in parameters.items():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name
    calls = capabilities[1]
    # Two layers: post-attn twice + second input norm + final norm.
    assert calls.count("norm_add") == 4
    assert calls.count("norm") == 5  # first input + q/k norms in both layers
    assert "silu" in calls and "rope_bwd" in calls
    if mxfp4:
        assert calls.count("qkv") == 2 and calls.count("gate_up") == 2
    handle.remove()
    assert "forward" not in model.model.layers[0].self_attn.__dict__
    assert not hasattr(model, "_atom_alignment_handle")


def test_mlp_gradient_matches_reference(capabilities):
    model = _model()
    ops.install_atom_op_alignment(model, True)
    mlp = model.model.layers[0].mlp
    x = torch.randn(2, 3, 128, dtype=torch.bfloat16, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()
    source = [mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight]
    ref_weights = [w.detach().clone().requires_grad_() for w in source]
    y = mlp(x)
    packed = torch.nn.functional.linear(reference_x, torch.cat(ref_weights[:2]))
    ref = torch.nn.functional.linear(ops._silu_reference(packed), ref_weights[2])
    dy = torch.randn_like(y)
    y.backward(dy)
    ref.backward(dy)
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, reference_x.grad, rtol=0, atol=0)
    for w, rw in zip(source, ref_weights):
        torch.testing.assert_close(w.grad, rw.grad, rtol=0, atol=0)


def test_current_weights_are_repacked_after_rebinding(capabilities):
    model = _model()
    ops.install_atom_op_alignment(model, True)
    mlp = model.model.layers[0].mlp
    x = torch.randn(1, 2, 128, dtype=torch.bfloat16)
    before = mlp(x)
    # FSDP may rebind parameter attributes with reset tensor versions.
    mlp.gate_proj.weight = torch.nn.Parameter(torch.zeros_like(mlp.gate_proj.weight))
    after = mlp(x)
    assert not torch.equal(before, after)
    assert torch.count_nonzero(after) == 0


def test_norm_and_residual_backward_matches_reference(capabilities):
    model = _model()
    ops.install_atom_op_alignment(model, False)
    norm = model.model.layers[0].post_attention_layernorm
    x = torch.randn(2, 3, 128, dtype=torch.bfloat16, requires_grad=True)
    r = torch.randn_like(x, requires_grad=True)
    rx, rr, rw = [t.detach().clone().requires_grad_() for t in (x, r, norm.weight)]
    out, residual = ops._norm(norm, x, r)
    reference = ops._norm_reference(rx + rr, rw, norm.variance_epsilon)
    dy, dr = torch.randn_like(out), torch.randn_like(residual)
    torch.autograd.backward((out, residual), (dy, dr))
    torch.autograd.backward((reference, rx + rr), (dy, dr))
    for actual, expected in ((x.grad, rx.grad), (r.grad, rr.grad), (norm.weight.grad, rw.grad)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_rope_batch_positions_gradient(capabilities):
    caps = capabilities[0]
    q = torch.randn(8, 4, 32, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(8, 2, 32, dtype=torch.bfloat16, requires_grad=True)
    angles = torch.randn(8, 16)
    c, s = angles.cos(), angles.sin()
    oq, ok = ops._RoPE.apply(q, k, c, s, caps)
    dq, dk = torch.randn_like(q), torch.randn_like(k)
    torch.autograd.backward((oq, ok), (dq, dk))
    torch.testing.assert_close(q.grad, _rotate(dq, c, -s, torch.arange(8)), rtol=0, atol=0)
    torch.testing.assert_close(k.grad, _rotate(dk, c, -s, torch.arange(8)), rtol=0, atol=0)


@pytest.mark.parametrize("rounded", ["cos", "sin", "both"])
def test_rope_rejects_rounded_frequencies_before_kernel(capabilities, rounded):
    q = torch.randn(4, 4, 32, dtype=torch.bfloat16)
    k = torch.randn(4, 2, 32, dtype=torch.bfloat16)
    angles = torch.randn(4, 16)
    cos, sin = angles.cos(), angles.sin()
    if rounded in ("cos", "both"):
        cos = cos.bfloat16()
    if rounded in ("sin", "both"):
        sin = sin.bfloat16()
    with pytest.raises(ops.AtomOpAlignmentError, match="FP32 cos/sin"):
        ops._RoPE.apply(q, k, cos, sin, capabilities[0])
    assert "rope" not in capabilities[1]


def test_decoder_input_casting_cannot_silently_round_rope(capabilities):
    model = _model()
    ops.install_atom_op_alignment(model, False)

    def simulate_fsdp_input_cast(module, args, kwargs):
        kwargs["position_embeddings"] = tuple(x.bfloat16() for x in kwargs["position_embeddings"])
        return args, kwargs

    hook = model.model.layers[0].register_forward_pre_hook(simulate_fsdp_input_cast, with_kwargs=True)
    try:
        with pytest.raises(ops.AtomOpAlignmentError, match="disable decoder FSDP input casting"):
            model(torch.tensor([[1, 2, 3]]), use_cache=False)
    finally:
        hook.remove()
    assert "rope" not in capabilities[1]


@pytest.mark.skipif(os.environ.get("LUMENRL_TEST_ATOM_ALIGNMENT_GPU") != "1",
                    reason="GPU tests require explicit opt-in")
@pytest.mark.parametrize("rounded", ["cos", "sin", "both"])
def test_gpu_rope_rejects_rounded_frequencies_before_kernel(rounded):
    assert torch.cuda.is_available()
    q = torch.randn(4, 4, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(4, 2, 128, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(4, 64, device="cuda")
    cos, sin = angles.cos(), angles.sin()
    if rounded in ("cos", "both"):
        cos = cos.bfloat16()
    if rounded in ("sin", "both"):
        sin = sin.bfloat16()

    def forbidden_kernel(*args, **kwargs):
        pytest.fail("Rounded frequencies reached the AITER RoPE callback")

    with pytest.raises(ops.AtomOpAlignmentError, match="FP32 cos/sin"):
        ops._RoPE.apply(q, k, cos, sin, SimpleNamespace(rope_fwd=forbidden_kernel))
    torch.cuda.synchronize()


def test_norm_weight_only_backward_and_noncontiguous_input(capabilities):
    model = _model()
    ops.install_atom_op_alignment(model, False)
    norm = model.model.layers[0].post_attention_layernorm
    x = torch.randn(3, 2, 128, dtype=torch.bfloat16).transpose(0, 1)
    r = torch.randn_like(x)
    rw = norm.weight.detach().clone().requires_grad_()
    out, residual = ops._norm(norm, x, r)
    reference = ops._norm_reference(x + r, rw, norm.variance_epsilon)
    dy = torch.randn_like(out)
    out.backward(dy)
    reference.backward(dy)
    torch.testing.assert_close(out, reference, rtol=0, atol=0)
    torch.testing.assert_close(residual, x + r, rtol=0, atol=0)
    torch.testing.assert_close(norm.weight.grad, rw.grad, rtol=0, atol=0)


def test_gradient_checkpointing_preserves_parameter_gradients(capabilities):
    model = _model()
    baseline = copy.deepcopy(model)
    ops.install_atom_op_alignment(baseline, True)
    baseline(torch.tensor([[1, 2, 3, 4]]), use_cache=False).logits.float().square().sum().backward()
    ops.install_atom_op_alignment(model, True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    calls = capabilities[1]
    calls.clear()
    out = model(torch.tensor([[1, 2, 3, 4]]), use_cache=False).logits
    assert calls.count("norm_add") == 4
    out.float().square().sum().backward()
    assert calls.count("norm_add") > 4  # layer carry recomputed through __call__
    ref_parameters = dict(baseline.named_parameters())
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        torch.testing.assert_close(parameter.grad, ref_parameters[name].grad, rtol=0, atol=0)


def test_core_residual_carry_matches_tensor_boundary_reference(capabilities):
    from transformers.masking_utils import create_causal_mask

    model = _model()
    ops.install_atom_op_alignment(model, False)
    core = model.model
    x = torch.randn(2, 4, 128, dtype=torch.bfloat16)
    positions = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])
    mask = create_causal_mask(config=core.config, inputs_embeds=x, attention_mask=None,
                              past_key_values=None, position_ids=positions)
    pe = core.rotary_emb(x, positions)
    expected = x
    for layer in core.layers:
        residual = expected
        normalized = ops._norm_reference(expected, layer.input_layernorm.weight,
                                         layer.input_layernorm.variance_epsilon)
        branch, _ = layer.self_attn(normalized, position_embeddings=pe, attention_mask=mask)
        residual = residual + branch
        normalized = ops._norm_reference(residual, layer.post_attention_layernorm.weight,
                                         layer.post_attention_layernorm.variance_epsilon)
        expected = residual + layer.mlp(normalized)
    expected = ops._norm_reference(expected, core.norm.weight, core.norm.variance_epsilon)
    capabilities[1].clear()
    seen = []
    handles = [layer.register_forward_hook(lambda module, args, output: seen.append(output))
               for layer in core.layers]
    try:
        actual = core(inputs_embeds=x, position_ids=positions,
                      attention_mask={"full_attention": mask}, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    torch.testing.assert_close(actual.last_hidden_state, expected, rtol=0, atol=0)
    assert actual.past_key_values is None and actual.hidden_states is None and actual.attentions is None
    assert len(seen) == 2 and all(isinstance(output, tuple) and len(output) == 2 for output in seen)
    assert capabilities[1].count("norm_add") == 4


@pytest.mark.parametrize("flag", ["output_hidden_states", "output_attentions"])
@pytest.mark.parametrize("source", ["config", "kwargs"])
def test_output_capture_is_explicitly_rejected(capabilities, flag, source):
    model = _model()
    ops.install_atom_op_alignment(model, False)
    kwargs = {flag: True} if source == "kwargs" else {}
    if source == "config":
        # HF's public setter rejects SDPA attentions before the adapter can inspect it.
        # Simulate a legacy/deserialized flag to test the adapter's own guard.
        setattr(model.config, "_output_attentions" if flag == "output_attentions" else flag, True)
    with pytest.raises(ops.AtomOpAlignmentError, match="capture"):
        model(torch.tensor([[1, 2]]), use_cache=False, **kwargs)


def test_core_input_contract_and_unknown_kwargs(capabilities):
    model = _model()
    ops.install_atom_op_alignment(model, False)
    core, ids = model.model, torch.tensor([[1, 2, 3]])
    embeds = core.embed_tokens(ids)
    output = core(input_ids=ids, use_cache=False).last_hidden_state
    torch.testing.assert_close(core(inputs_embeds=embeds, use_cache=False).last_hidden_state,
                               output, rtol=0, atol=0)
    for arguments in ({}, {"input_ids": ids, "inputs_embeds": embeds}):
        with pytest.raises(ValueError, match="exactly one"):
            core(use_cache=False, **arguments)
    with pytest.raises(ops.AtomOpAlignmentError, match="Unsupported model"):
        core(input_ids=ids, use_cache=False, cache_position=torch.arange(3))
    with pytest.raises(ops.AtomOpAlignmentError, match="tuple mode"):
        core(input_ids=ids, use_cache=False, return_dict=False)
    # The untouched outer HF can_return_tuple decorator owns top-level mode.
    assert isinstance(model(ids, use_cache=False, return_dict=False), tuple)


def test_reentrant_checkpointing_rejected(capabilities):
    model = _model()
    ops.install_atom_op_alignment(model, False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    with pytest.raises(ops.AtomOpAlignmentError, match="non-reentrant"):
        model(torch.tensor([[1, 2]]), use_cache=False)


def test_bf16_callback_backward_matches_native_torch():
    x = torch.randn(2, 3, 32, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(64, 32, dtype=torch.bfloat16, requires_grad=True)
    rx, rw = x.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
    y = ops._BF16Linear.apply(x, w, torch.nn.functional.linear)
    reference = torch.nn.functional.linear(rx, rw)
    dy = torch.randn_like(y)
    y.backward(dy)
    reference.backward(dy)
    torch.testing.assert_close(x.grad, rx.grad, rtol=0, atol=0)
    torch.testing.assert_close(w.grad, rw.grad, rtol=0, atol=0)


@pytest.mark.parametrize("invalid", ["model_type", "tp", "activation", "attention", "rope"])
def test_unsupported_model_rejected_without_mutation(capabilities, invalid):
    model = _model()
    if invalid == "model_type":
        model.config.model_type = "qwen3_moe"
    elif invalid == "tp":
        model.config.pretraining_tp = 2
    elif invalid == "activation":
        model.config.hidden_act = "gelu"
    elif invalid == "attention":
        model.config._attn_implementation = "eager"
    else:
        model.config.rope_parameters["rope_type"] = "dynamic"
    with pytest.raises(ops.AtomOpAlignmentError):
        ops.install_atom_op_alignment(model, True)
    assert all("_atom_ops" not in m.__dict__ for m in model.modules())


def test_capability_failure_is_atomic(monkeypatch):
    model = _model()

    def unavailable(*args):
        raise ops.AtomOpAlignmentError("missing public rope backward")

    monkeypatch.setattr(ops, "_probe_capabilities", unavailable)
    monkeypatch.setattr(ops, "_require_packed_attention", lambda: None)
    with pytest.raises(ops.AtomOpAlignmentError, match="rope backward"):
        ops.install_atom_op_alignment(model, False)
    assert all("_atom_ops" not in m.__dict__ for m in model.modules())


@pytest.mark.parametrize("registered", [True, False])
def test_packed_attention_probe_requires_actual_signature(monkeypatch, registered):
    import transformers.modeling_utils as modeling_utils

    def _varlen_attention_forward(*args, **kwargs):
        pass

    def get_interface(name, default):
        assert name == "sdpa" and default is None
        return _varlen_attention_forward if registered else default

    monkeypatch.setattr(modeling_utils.ALL_ATTENTION_FUNCTIONS, "get_interface", get_interface)
    if registered:
        ops._require_packed_attention()
    else:
        with pytest.raises(ops.AtomOpAlignmentError, match="not registered"):
            ops._require_packed_attention()


def test_cache_decode_rejected(capabilities):
    model = _model()
    ops.install_atom_op_alignment(model, False)
    with pytest.raises(ops.AtomOpAlignmentError, match="cache"):
        model(torch.tensor([[1, 2]]), use_cache=True)


@pytest.mark.skipif(os.environ.get("LUMENRL_TEST_ATOM_ALIGNMENT_GPU") != "1",
                    reason="GPU tests require explicit opt-in")
def test_gpu_norm_silu_rope_numerics():
    assert torch.cuda.is_available()
    caps = ops._probe_capabilities(False, torch.nn.functional.linear)
    norm = SimpleNamespace(_atom_ops=caps, variance_epsilon=1e-6,
                           weight=torch.ones(128, device="cuda", dtype=torch.bfloat16, requires_grad=True))
    x = torch.randn(3, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out = ops._norm(norm, x)
    rx, rw = x.detach().clone().requires_grad_(), norm.weight.detach().clone().requires_grad_()
    reference = ops._norm_reference(rx, rw, norm.variance_epsilon)
    dy = torch.randn_like(x)
    out.backward(dy)
    reference.backward(dy)
    torch.testing.assert_close(out, reference, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, rx.grad, rtol=0, atol=0)
    torch.testing.assert_close(norm.weight.grad, rw.grad, rtol=0, atol=0)
    packed = torch.randn(3, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    reference_packed = packed.detach().clone().requires_grad_()

    def silu_forward(a):
        output = a.new_empty((a.shape[0], a.shape[-1] // 2))
        caps.silu(output, a.contiguous())
        return output

    activated = ops._Recomputed.apply(silu_forward, ops._silu_reference, packed)
    reference_activated = ops._silu_reference(reference_packed)
    dactivation = torch.randn_like(activated)
    activated.backward(dactivation)
    reference_activated.backward(dactivation)
    torch.testing.assert_close(activated, reference_activated, rtol=0.008, atol=0.008)
    assert packed.grad is not None and reference_packed.grad is not None
    for actual, expected in zip(packed.grad.chunk(2, -1), reference_packed.grad.chunk(2, -1)):
        # dgate and dup must match the fp32 SiLU*up reference independently;
        # an all-zero/up-only gradient cannot hide in a combined tensor metric.
        assert torch.isfinite(actual).all() and actual.abs().sum() > 0
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    q = torch.randn(8, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(8, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    angles = torch.randn(8, 64, device="cuda")
    c, s, positions = angles.cos(), angles.sin(), torch.arange(8, device="cuda")
    oq, ok = ops._RoPE.apply(q, k, c, s, caps)
    dq, dk = torch.randn_like(q), torch.randn_like(k)
    torch.autograd.backward((oq, ok), (dq, dk))
    for actual, expected in ((oq, _rotate(q, c, s, positions)), (ok, _rotate(k, c, s, positions)),
                             (q.grad, _rotate(dq, c, -s, positions)), (k.grad, _rotate(dk, c, -s, positions))):
        # BF16 fused multiply-add may round differently from separate torch ops.
        snr = 10 * torch.log10(expected.float().square().sum() /
                             (expected.float() - actual.float()).square().sum().clamp_min(1e-30))
        assert snr > 35
    torch.cuda.synchronize()


@pytest.mark.skipif(os.environ.get("LUMENRL_TEST_ATOM_ALIGNMENT_GPU") != "1",
                    reason="GPU tests require explicit opt-in")
@pytest.mark.parametrize("projection,rows", [("qkv", (256, 128, 128)), ("gate_up", (256, 256))])
@pytest.mark.parametrize("tokens", [64, 257])
def test_gpu_mxfp4_fused_matches_separate_snr(projection, rows, tokens):
    assert torch.cuda.is_available()
    caps = ops._probe_capabilities(True, torch.nn.functional.linear)
    torch.manual_seed(127)
    x = torch.randn(tokens, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    weights = [(torch.randn(n, 128, device="cuda", dtype=torch.bfloat16) * 0.02).requires_grad_()
               for n in rows]
    ref_weights = [w.detach().clone().requires_grad_() for w in weights]
    with torch.no_grad():
        packed, scale = caps.quantize(torch.cat(weights), block_size=32, use_sr=False, shuffle_data=False)
        separate_operands = [caps.quantize(w, block_size=32, use_sr=False, shuffle_data=False)
                             for w in ref_weights]
    # Each segment begins at a 32-row tile boundary: weight quantization bytes
    # must match before GEMM/gradient comparisons can be interpreted.
    offset = 0
    for n, (data, scales) in zip(rows, separate_operands):
        assert torch.equal(packed[offset:offset + n], data)
        assert torch.equal(scale[offset // 32:(offset + n) // 32], scales)
        offset += n
    function = caps.qkv if projection == "qkv" else caps.gate_up
    actual = function(x, *weights, packed, scale, block_size=32)
    reference = torch.cat([
        caps.linear(ref_x, w, scaling_type="mxfp4", block_size=32,
                    fp8_weight_cache=data, fp8_weight_scale=scales)
        for w, (data, scales) in zip(ref_weights, separate_operands)
    ], dim=-1)
    dy = torch.randn_like(actual)
    python_state = random.getstate()
    gpu_state = torch.cuda.get_rng_state()
    try:
        random.seed(521)
        torch.cuda.manual_seed(521)
        actual.backward(dy)
        random.seed(521)
        torch.cuda.manual_seed(521)
        reference.backward(dy)
        torch.cuda.synchronize()
    finally:
        random.setstate(python_state)
        torch.cuda.set_rng_state(gpu_state)

    def assert_snr(expected, got, minimum, label):
        assert expected is not None and got is not None, label
        assert torch.isfinite(expected).all() and torch.isfinite(got).all(), label
        assert expected.abs().sum() > 0 and got.abs().sum() > 0, label
        snr = 10 * torch.log10(expected.float().square().sum() /
                             (expected.float() - got.float()).square().sum().clamp_min(1e-30))
        assert snr >= minimum, f"{projection}/{tokens}/{label}: {snr.item():.2f} dB < {minimum} dB"

    # Fused N changes tuned GEMM/split-K choices; backward also changes SR
    # partition/launch order. These predeclared limits permit quantized noise
    # (10 dB ~= 0.316 relative L2), not missing/zero/incorrectly routed grads.
    assert_snr(reference, actual, 25, "forward")
    assert_snr(ref_x.grad, x.grad, 10, "dinput")
    for index, (w, rw) in enumerate(zip(weights, ref_weights)):
        assert_snr(rw.grad, w.grad, 10, f"dweight[{index}]")


@pytest.mark.skipif(os.environ.get("LUMENRL_TEST_ATOM_ALIGNMENT_GPU") != "1",
                    reason="GPU tests require explicit opt-in; never run remotely by default")
@pytest.mark.parametrize("mxfp4", [False, True])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_gpu_public_forward_backward(mxfp4, checkpointing):
    assert torch.cuda.is_available()
    model = _model("cuda")
    # Caller must register the existing Lumen+packing backend and plain env
    # before this explicit GPU integration target; do not replace attention.
    from lumen.ops.attention.hf_patch import patch_hf_sdpa
    from lumenrl.engine.training.packing import PackingContext, patch_attention_for_packing

    patch_hf_sdpa()
    assert patch_attention_for_packing()
    ops.install_atom_op_alignment(model, mxfp4)
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    calls = []
    caps = model.model._atom_ops
    actual_norm_add = caps.norm_add

    def counted_norm_add(*args, **kwargs):
        calls.append("norm_add")
        return actual_norm_add(*args, **kwargs)

    caps.norm_add = counted_norm_add
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], device="cuda")
    cu = torch.tensor([0, 4, 8], device="cuda", dtype=torch.int32)
    positions = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]], device="cuda")
    with PackingContext(cu, 4):
        output = model(ids, position_ids=positions, use_cache=False).logits
        assert calls.count("norm_add") == 4  # both posts + next input + final norm
        output.float().square().mean().backward()
    if checkpointing:
        assert calls.count("norm_add") > 4
    torch.cuda.synchronize()
    assert torch.isfinite(output).all()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
