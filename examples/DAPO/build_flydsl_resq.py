"""Build an isolated Qwen3 AITER overlay for xdai/lumen-rl-a4w4:v2.

Run inside a disposable container before importing aiter. Never change a
shared install. The overlay specializes the mixed A4W4 ABI, not BF16.
"""

import argparse
import hashlib
from pathlib import Path
from textwrap import indent

# Ping/pong hold the two A planes of one K tile. Both MFMA groups consume
# the very same B SSA values; no second weight fetch or intermediate output.
_FC1 = """for ki in range_constexpr(0, klen, tile_k):
    k = body_k_base_idx + ki
    gate_w, up_w = load_b_tile(k // b_byte_div)
    plane_x_rsrc, plane_s_rsrc = x_rsrc, sx_rsrc
    sa, sg, su = prefetch_ab_scale_tile(k // (pack_K * 128))
    if const_expr(use_async_copy):
        prefetch_x_to_lds(k, body_lds_x_pong)
    else:
        store_x_tile_to_lds(load_x_tile(k), body_lds_x_pong)
    plane_x_rsrc, plane_s_rsrc = residual_x, residual_s
    sr, _, _ = prefetch_ab_scale_tile(k // (pack_K * 128))
    if const_expr(use_async_copy):
        prefetch_x_to_lds(k, body_lds_x_ping)
    else:
        store_x_tile_to_lds(load_x_tile(k), body_lds_x_ping)
    gpu.barrier()
    main_a = prefetch_full_a_from_lds(body_lds_x_pong)
    acc_gate, acc_up, _ = compute_tile(acc_gate, acc_up, gate_w, up_w, main_a, sa, sg, su)
    residual_a = prefetch_full_a_from_lds(body_lds_x_ping)
    acc_gate, acc_up, epilogue_pf = compute_tile(
        acc_gate, acc_up, gate_w, up_w, residual_a, sr, sg, su,
        prefetch_epilogue=(ki + tile_k == klen))
    gpu.barrier()
"""

_FC2 = """if const_expr(r216_defer_tid):
    emit_tid_lds_prologue()
for ki in range_constexpr(0, inter_dim, tile_k):
    k = fx.Index(ki)
    w = load_b_tile(k // b_byte_div)
    plane_x, plane_x_rsrc, plane_s_rsrc = arg_x, x_rsrc, sx_rsrc
    sa, sb = prefetch_ab_scale_tile(k_base(ki), k_shift_bits(ki))
    if const_expr(use_async_copy):
        prefetch_x_to_lds(k, lds_base_cur)
    else:
        store_x_tile_to_lds(load_x_tile(k), lds_base_cur)
    plane_x, plane_x_rsrc, plane_s_rsrc = residual_ptr, residual_x, residual_s
    sr = load_a_scale_tile(k_base(ki), k_shift_bits(ki))
    if const_expr(use_async_copy):
        prefetch_x_to_lds(k, lds_base_nxt)
    else:
        store_x_tile_to_lds(load_x_tile(k), lds_base_nxt)
    gpu.barrier()
    acc, _ = compute_tile(acc, w, lds_base_cur, sa, sb)
    acc, epilogue_pf = compute_tile(acc, w, lds_base_nxt, sr, sb,
        prefetch_epilogue=(ki + tile_k == inter_dim))
    gpu.barrier()
"""


def specialize(source, stage):
    # Retain the image's loaders, MFMA implementation and epilogues.
    start = source.index(
        "                def load_x(idx_i32):",
        source.index(f"def compile_mixed_moe_gemm{stage}_common("),
    )
    stop = (
        source.index(
            "\n                bias_pf = None"
            if stage == 1
            else "\n                tw_pf = None",
            start,
        )
        + 1
    )
    loop = source.index(
        "                k0 = body_k_base_idx"
        if stage == 1
        else "                k0 = fx.Index(0)",
        start,
    )
    loaders = (
        source[start:loop]
        .replace("sx_rsrc", "plane_s_rsrc")
        .replace("x_rsrc", "plane_x_rsrc")
        .replace("arg_x", "plane_x")
    )
    body = source[loop:stop]
    init = body.index(
        "                acc_gate = [acc_init]"
        if stage == 1
        else "                acc = [acc_init]"
    )
    end = body.index(
        "                k1 = body_k_base_idx"
        if stage == 1
        else "                lds_base_pong = lds_base_cur",
        init,
    )
    accumulators = body[init:end]
    prologue = ""
    if stage == 1:
        prologue = body[body.index("                c_tile_m_idx = tile_m") : init]
    # Loaders close over the current plane's resources at IR emission time.
    rows = "tokens_in" if stage == 1 else "fx.Index(i32_x_rows)"
    k = 2048 if stage == 1 else 768
    header = f"""                plane_bytes = {rows} * {k // 2}
                scale_bytes = (tokens_in * 8 + 32768) * {k // 32}
                residual_ptr = fx.recast_iter(fx.Uint8, arg_x) + fx.Int64(plane_bytes)
                residual_scale = fx.recast_iter(fx.Uint8, arg_scale_x) + fx.Int64(scale_bytes)
                residual_x = ptr_rsrc(residual_ptr, fx.Int32(plane_bytes))
                residual_s = ptr_rsrc(residual_scale, sx_nbytes_i32)
"""
    return (
        source[:start]
        + loaders
        + accumulators
        + header
        + prologue
        + indent(_FC1 if stage == 1 else _FC2, " " * 16)
        + source[stop:]
    )


def kernels(src):
    # Only specialize FP4. Other mixed precisions do not use this overlay.
    for stage in (1, 2):
        src = specialize(src, stage)
    src = src.replace(
        '    is_f4_a = a_dtype == "fp4"',
        """    is_f4_a = a_dtype == "fp4"
    if not (is_f4_a and b_dtype == 'fp4' and (model_dim, inter_dim, experts, topk) == (2048, 768, 128, 8)):
        raise ValueError('ResQ mixed kernel requires Qwen3 A4W4')""",
    )
    return src.replace("mfma_moe1_", "resq_mfma_moe1_").replace(
        "mfma_moe2_", "resq_mfma_moe2_"
    )


def dispatch(src):
    start = src.index(
        "    if prequantized_a1 is not None:", src.index("def fused_moe_2stages(")
    )
    src = (
        src[:start]
        + """    dual = quant_type == QuantType.per_1x32 and q_dtype_a == dtypes.fp4x2
    if dual:
        from lumenrl.quantization.flydsl_resq import pack
        if (getattr(metadata.stage1, 'func', None) is not _flydsl_stage1_wrapper
                or getattr(metadata.stage2, 'func', None) is not _flydsl_stage2_wrapper
                or metadata.fuse_quant or metadata.skip_inter_quant or prequantized_a1 is not None
                or (E, model_dim, inter_dim, topk) != (128, 2048, 768, 8)):
            raise RuntimeError(f'Incompatible AITER ResQ dispatch: {metadata}')
        a1, a1_scale = pack(hidden_states, sorted_ids, num_valid_ids, token_num, fc2=False)
    elif prequantized_a1 is not None:
"""
        + src[src.index("        if quant_type != QuantType.per_1x32:", start) :]
    )
    src = src.replace(
        "    if isinstance(a2, tuple) and (",
        """    if dual:
        a2, a2_scale = pack(a2.view(-1, inter_dim), sorted_ids, num_valid_ids, token_num, fc2=True)
        a2 = a2.view(token_num, topk, -1)
    elif isinstance(a2, tuple) and (""",
    )
    marker = "        _base_kn1 = flydsl_kernel_name(\n            1, _a_type, _w_type, _out_type, _tile_m, 128, 256"
    assert src.count(marker) == 1
    src = src.replace(
        marker,
        """        if _a_type == _w_type == 'fp4' and (model_dim, inter_dim) == (2048, 768):
            # The paired K loop benefits from larger M tiles at 1K tokens,
            # but decode needs M32 to avoid padding sparse expert routes.
            if token == 1024:
                _tile_m = 64
            _tile_m = int(os.environ.get('RESQ_TILE_M', _tile_m))
            if _tile_m not in (32, 64, 128):
                raise ValueError('Unsupported RESQ_TILE_M')
"""
        + marker,
    )
    return src + "\nLUMENRL_DUAL_PLANE = True\n"


def launcher(src):
    for x, scale in [("a", "a1_scale"), ("inter_states", "a2_scale")]:
        marker = f"    flat_a_scale = (\n        {scale}.view(-1)"
        assert src.count(marker) == 1
        src = src.replace(
            marker,
            f"""    if a_dtype == 'fp4':
        for operand in ({x}, {scale}):
            if (operand is None or not operand.is_contiguous() or operand.storage_offset()
                    or operand.untyped_storage().nbytes() != operand.nbytes * 2):
                raise RuntimeError('ResQ requires a contiguous dual-plane activation and scale')
"""
            + marker,
        )
    return src


def sonic_kernel(src):
    # Preserve all stock backward and single-plane specializations. The residual
    # consumes the same B and E8M0 scale registers before accumulator cast.
    src = src.replace(
        "    A_scales_ptr=None,",
        "    A_scales_ptr=None,\n    Residual=None,\n    Residual_scales=None,",
        1,
    )
    dot = '                acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)'
    assert src.count(dot) == 1
    return src.replace(
        dot,
        dot
        + """
                if Residual is not None:
                    r = tl.load(Residual + a_row_idx[:, None] * (K // 2) + a_byte_k[None, :],
                                m_mask[:, None] & (a_byte_k[None, :] < K // 2), 0)
                    sr = tl.load(Residual_scales + a_row_idx[:, None] * (K // 32) + a_scale_k[None, :],
                                 m_mask[:, None] & (a_scale_k[None, :] < K // 32), 127)
                    acc = tl.dot_scaled(r, sr, "e2m1", b, sb, "e2m1", acc)""",
    )


def sonic_launcher(src):
    src = src.replace(
        "    quantized_activation=None,",
        "    quantized_activation=None,\n    residual=None,",
        1,
    )
    src = src.replace(
        '    offsets = metadata["offsets"]\n    expert_block_base =',
        """    if residual is not None:
        if activation_format != 'mxfp4' or mapped_activation or quantized_activation is None:
            raise ValueError('dual-A requires plain MXFP4 activations')
        for p, r in zip(quantized_activation, residual, strict=True):
            if (p.shape, p.dtype, p.device) != (r.shape, r.dtype, r.device) or not r.is_contiguous():
                raise ValueError('residual layout must match main plane')
        bk = 256
        cfg = dict(cfg, num_stages=1)
    offsets = metadata["offsets"]
    expert_block_base =""",
    )
    assert "bk = 256" in src
    return src.replace(
        "        A_scales_ptr=a_scales,",
        """        A_scales_ptr=a_scales,
        Residual=residual[0] if residual is not None else None,
        Residual_scales=residual[1] if residual is not None else None,""",
    )


def lumen_sonic(src):
    # Megatron's TransformerBlock.sharded_state_dict rewrites layer prefixes on
    # ShardedTensorFactory.key; derive the checkpoint key from the rewritten key
    # rather than the construction-time closure prefix so mixed Sonic+BF16-tail
    # models assemble one complete 48-layer ShardedTensor.
    old = (
        '''    local_key = f"{prefix}{'w1' if layer_name == 'linear_fc1' else 'w2'}"'''
    )
    assert src.count(old) == 1
    src = src.replace(
        old,
        '''    leaf_key = "w1" if layer_name == "linear_fc1" else "w2"
    local_key = f"{prefix}{leaf_key}"''',
        1,
    )
    old_body = '''        shards = []
        for local_index in range(num_local_experts):
            global_index = global_indices[local_index]
            expert_tensor = data[local_index].transpose(0, 1)
            if singleton_local_shards:
                checkpoint_key = f"{prefix}experts.{global_index}.{layer_name}.weight"
                expert_offsets = sharded_offsets
                prepend_axis_num = len(sharded_offsets)
            else:
                checkpoint_key = f"{prefix}experts.{layer_name}.weight"'''
    assert src.count(old_body) == 1
    src = src.replace(
        old_body,
        '''        key_prefix = key[: -len(leaf_key)] if key.endswith(leaf_key) else prefix
        shards = []
        for local_index in range(num_local_experts):
            global_index = global_indices[local_index]
            expert_tensor = data[local_index].transpose(0, 1)
            if singleton_local_shards:
                checkpoint_key = f"{key_prefix}experts.{global_index}.{layer_name}.weight"
                expert_offsets = sharded_offsets
                prepend_axis_num = len(sharded_offsets)
            else:
                checkpoint_key = f"{key_prefix}experts.{layer_name}.weight"''',
        1,
    )
    old_remap = '''        """Map SequentialMLP or TEGroupedMLP checkpoint keys to Sonic storage."""\n        layout_key = f"{prefix}expert_layout"'''
    assert src.count(old_remap) == 1
    src = src.replace(
        old_remap,
        '''        """Map SequentialMLP or TEGroupedMLP checkpoint keys to Sonic storage."""
        for key in [k for k in state_dict if k.startswith(prefix) and k.endswith("._extra_state")]:
            state_dict.pop(key, None)
        layout_key = f"{prefix}expert_layout"''',
        1,
    )
    old_ret = """                on_merge=on_merge,\n            ),\n        }"""
    assert src.count(old_ret) == 1
    return src.replace(
        old_ret,
        """                on_merge=on_merge,
            ),
            **self._extra_state_shards(prefix, sharded_offsets, singleton_local_shards, global_indices, replica_id, ep_size),
        }

    @staticmethod
    def _extra_state_shards(prefix, sharded_offsets, singleton_local_shards, global_indices, replica_id, ep_size):
        from megatron.core.dist_checkpointing.mapping import ShardedObject

        num_global_experts = ep_size * len(global_indices)
        prefix_dims = tuple(off[2] for off in sharded_offsets)
        prefix_offs = tuple(off[1] for off in sharded_offsets)
        out = {}
        for local_idx, global_idx in enumerate(global_indices):
            for layer_name in ("linear_fc1", "linear_fc2"):
                local_k = f"{prefix}local_experts.{local_idx}.{layer_name}._extra_state"
                if singleton_local_shards:
                    ckpt_k = f"{prefix}experts.{global_idx}.{layer_name}._extra_state"
                    shape = (*prefix_dims, 1)
                    offset = (*prefix_offs, 0)
                else:
                    ckpt_k = f"{prefix}experts.{layer_name}._extra_state"
                    shape = (*prefix_dims, num_global_experts)
                    offset = (*prefix_offs, global_idx)
                out[local_k] = ShardedObject(ckpt_k, None, shape, offset, replica_id)
        return out""",
        1,
    )


FILES = {
    "ops/triton/gemm/grouped/sonic_mxfp4.py": (
        "7cfcf28445af22d2c0df6425f1bdfef080c30770fee2856a8a78e1d02815a347",
        sonic_launcher,
    ),
    "ops/triton/_triton_kernels/moe/sonicmoe/grouped_gemm_triton.py": (
        "813a5d2e031ed0dc550d4c988a6cd020be319dbacfc197b5af2f82dc2fcb6962",
        sonic_kernel,
    ),
    "fused_moe.py": (
        "552a1ad15dc4234b00e66cbc6692ba6956c20819a2e90b440a4a6b16ff828d16",
        dispatch,
    ),
    "ops/flydsl/moe_kernels.py": (
        "13f222b1ef2b94bffb71a628bc99d2e1db8e235aaa1288a94f6bcd11dbca1e9d",
        launcher,
    ),
    "ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py": (
        "fcd4ce50443864dfa81bca1c2801b987a31fab7bcb694ab74ed7e36c622538bd",
        kernels,
    ),
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path("/app/aiter-test/aiter"))
    args = parser.parse_args()
    for name, (digest, transform) in FILES.items():
        data = (args.root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f"Unsupported AITER revision: {name}")
        result = transform(data.decode().replace("\r\n", "\n"))
        compile(result, name, "exec")
        dst = args.out / name
        dst.parent.mkdir(exist_ok=True, parents=True)
        dst.write_bytes(result.encode())
    lumen_src = Path("/workspace/ATOM/atomrl/lumen/modules/sonic_moe.py")
    if lumen_src.is_file():
        raw = lumen_src.read_bytes()
        if (
            hashlib.sha256(raw).hexdigest()
            != "7d591ff67a99902b945768633fabe24fd3a22de2f310879700ef38827f2a83a9"
        ):
            raise RuntimeError("Unsupported Lumen sonic_moe.py revision")
        patched = lumen_sonic(raw.decode().replace("\r\n", "\n"))
        compile(patched, "sonic_moe.py", "exec")
        lumen_dst = args.out / "lumen/modules/sonic_moe.py"
        lumen_dst.parent.mkdir(exist_ok=True, parents=True)
        lumen_dst.write_bytes(patched.encode())
