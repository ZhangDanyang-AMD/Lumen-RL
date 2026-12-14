"""Build an isolated Qwen3 AITER overlay for xdai/lumen-rl-a4w4:v2.

Run inside a disposable container before importing aiter. Never change a
shared install. The overlay specializes the mixed A4W4 ABI, not BF16.
"""

import argparse
import hashlib
from pathlib import Path
from textwrap import indent


def specialize(source, stage):
    # Keep the image's exact pipelined K loop (including split B loads, LDS
    # barriers and tails). Emit it twice into ONE FlyDSL kernel, with the
    # accumulator live across planes. Only the second pass runs the epilogue.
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
    body = body[:init] + body[end:]
    # Loaders close over the current plane's resources at IR emission time.
    rows = "tokens_in" if stage == 1 else "fx.Index(i32_x_rows)"
    k = 2048 if stage == 1 else 768
    header = f"""                for plane in range_constexpr(2):
                    if const_expr(plane == 1):
                        gpu.barrier()
                    plane_bytes = {rows} * {k // 2}
                    scale_bytes = (tokens_in * 8 + 32768) * {k // 32}
                    plane_x = fx.recast_iter(fx.Uint8, arg_x) + fx.Int64(plane_bytes * plane)
                    plane_s = fx.recast_iter(fx.Uint8, arg_scale_x) + fx.Int64(scale_bytes * plane)
                    plane_x_rsrc = ptr_rsrc(plane_x, fx.Int32(plane_bytes))
                    plane_s_rsrc = ptr_rsrc(plane_s, sx_nbytes_i32)
"""
    return (
        source[:start]
        + loaders
        + accumulators
        + header
        + indent(body, "    ")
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


FILES = {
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
        result = transform(data.decode())
        compile(result, name, "exec")
        dst = args.out / name
        dst.parent.mkdir(exist_ok=True, parents=True)
        dst.write_bytes(result.encode())
