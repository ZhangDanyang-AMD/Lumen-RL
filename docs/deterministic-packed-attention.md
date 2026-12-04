# Deterministic packed attention backward

FSDP training can opt into AITER's deterministic attention backward:

```yaml
policy:
  training:
    fsdp_cfg:
      deterministic_attention: true
```

The default is `false`. This model-local setting is passed to `aiter.flash_attn_varlen_func` during the packed forward, so its autograd context selects the corresponding backward. It does not enable global PyTorch deterministic algorithms or change non-packed attention, model precision, sampling, loss, learning rate, or clipping.

On the tested gfx950 installation, the opt-in selects the generic deterministic `mha_varlen_bwd` backend instead of nondeterministic FA3 backward. Both were accurate on captured full-length causal GQA operands; deterministic backward repeated byte-identically while FA3 showed small dQ-only differences. First-use compilation and additional backward time/memory may be required.

This is not a claim that all distributed reductions become bitwise deterministic, or that the training memory/transport failures are fixed. End-to-end stability and checkpoint/resume validation remain separate gates.
