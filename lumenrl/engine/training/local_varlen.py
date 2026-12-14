"""Packed causal self-attention for Megatron's local Qwen3 layer spec (CP=1)."""

from types import MethodType


def install_local_varlen(model):
    from megatron.core.transformer.dot_product_attention import DotProductAttention
    from megatron.core.transformer.enums import AttnMaskType

    try:
        from aiter.ops.mha import flash_attn_varlen_func
    except ImportError as exc:
        raise RuntimeError(
            "Packed local attention requires AITER varlen forward and backward"
        ) from exc

    def forward(
        self,
        query,
        key,
        value,
        attention_mask,
        attn_mask_type=None,
        attention_bias=None,
        packed_seq_params=None,
        **kwargs,
    ):
        ps = packed_seq_params
        if ps is None:
            return self._sbhd_forward(
                query,
                key,
                value,
                attention_mask,
                attn_mask_type=attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=None,
                **kwargs,
            )
        if (
            kwargs
            or ps.qkv_format != "thd"
            or attention_mask is not None
            or attention_bias is not None
            or (attn_mask_type if attn_mask_type is not None else self.attn_mask_type)
            != AttnMaskType.causal
        ):
            raise ValueError(
                "Only causal THD self-attention without extra masks is supported"
            )
        return flash_attn_varlen_func(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            ps.cu_seqlens_q,
            ps.cu_seqlens_kv,
            ps.max_seqlen_q,
            ps.max_seqlen_kv,
            dropout_p=0.0,
            softmax_scale=self.softmax_scale,
            causal=True,
            return_lse=True,
        )[0]

    cores = [layer.self_attention.core_attention for layer in model.decoder.layers]
    if not cores or any(
        type(core) is not DotProductAttention
        or core.attention_dropout.p
        or core.config.apply_query_key_layer_scaling
        or getattr(core.config, "window_size", None) is not None
        for core in cores
    ):
        raise ValueError("Expected plain local Qwen3 attention with zero dropout")
    for core in cores:
        if not hasattr(core, "_sbhd_forward"):
            core._sbhd_forward = core.forward
            core.forward = MethodType(forward, core)
