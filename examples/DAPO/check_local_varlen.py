"""Real gfx950 THD forward, backward and sequence-boundary checks, Qwen3 GQA."""

from types import SimpleNamespace

import torch
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.enums import AttnMaskType

from lumenrl.engine.training.local_varlen import install_local_varlen


def main():
    torch.manual_seed(42)
    core = DotProductAttention.__new__(DotProductAttention)
    torch.nn.Module.__init__(core)
    core.attention_dropout = torch.nn.Dropout(0.0)
    core.softmax_scale = 128**-0.5
    core.attn_mask_type = AttnMaskType.causal
    core.config = SimpleNamespace(apply_query_key_layer_scaling=False)
    layer = SimpleNamespace(self_attention=SimpleNamespace(core_attention=core))
    install_local_varlen(SimpleNamespace(decoder=SimpleNamespace(layers=[layer])))
    lengths = [17, 255, 511, 122]
    cu = torch.tensor([0, *lengths], device="cuda").cumsum(0, dtype=torch.int32)
    ps = SimpleNamespace(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        max_seqlen_q=max(lengths),
        max_seqlen_kv=max(lengths),
    )
    args = [
        torch.randn(
            sum(lengths),
            n,
            128,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        for n in (32, 4, 4)
    ]
    y = core(*args, None, packed_seq_params=ps)
    dy = torch.randn_like(y)
    grads = torch.autograd.grad(y, args, dy)
    refs = []
    for q, k, v in zip(*(a.float().split(lengths) for a in args)):
        q = q.transpose(0, 1)
        k, v = (t.transpose(0, 1).repeat_interleave(8, 0) for t in (k, v))
        score = (q @ k.transpose(1, 2)) * core.softmax_scale
        causal = torch.ones(score.shape[-2:], device="cuda", dtype=torch.bool).triu(1)
        refs.append(
            (score.masked_fill(causal, -torch.inf).softmax(-1) @ v).transpose(0, 1)
        )
    ref = torch.cat(refs)
    golden = torch.autograd.grad(ref, args, dy.float())
    for name, actual, expected in zip(
        ("y", "dq", "dk", "dv"), (y, *grads), (ref, *golden)
    ):
        err = (actual.float() - expected.float()).norm() / expected.float().norm()
        print("THD relative L2", name, err.item())
        assert err < 0.015
    with torch.no_grad():
        for a in args:
            a[: lengths[0]].zero_()
        changed = core(*args, None, packed_seq_params=ps)
        assert torch.equal(changed[lengths[0] :], y[lengths[0] :])
    torch.cuda.synchronize()
    print("THD_ISOLATION_OK")


if __name__ == "__main__":
    main()
