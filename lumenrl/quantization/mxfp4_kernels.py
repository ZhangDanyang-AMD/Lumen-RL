"""Triton kernels for the MXFP4 ResQ activation path."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from aiter.ops.triton._triton_kernels.quant.quant import _mxfp4_quant_op

_BLOCK_M = 32
_BLOCK_K = 128


@triton.jit
def _e2m1_decode(packed, scale, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    code = tl.join(packed & 0xF, packed >> 4).reshape(BLOCK_M, BLOCK_K).to(tl.int32)
    exp = (code >> 1) & 3
    man = (code & 1).to(tl.float32)
    mag = tl.where(exp == 0, 0.5 * man, (1.0 + 0.5 * man) * tl.exp2((exp - 1).to(tl.float32)))
    val = tl.where((code & 8) != 0, -mag, mag).reshape(BLOCK_M, BLOCK_K // 32, 32)
    return (val * tl.exp2(scale.to(tl.float32) - 127.0)[:, :, None]).reshape(BLOCK_M, BLOCK_K)


@triton.jit
def _resq_quant_kernel(
    x_ptr, p_ptr, s_ptr, M, K, stride_xm,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_p = tl.program_id(1) * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
    offs_s = tl.program_id(1) * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32)
    row = (offs_m < M)[:, None]
    x = tl.load(
        x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :],
        mask=row & (offs_k < K)[None, :], other=0.0,
    ).to(tl.float32)
    xp, xs = _mxfp4_quant_op(x, BLOCK_K, BLOCK_M, 32)
    # The residual is rounded to bf16 first, exactly as the unfused path feeds it.
    d = (x - _e2m1_decode(xp, xs, BLOCK_M, BLOCK_K)).to(tl.bfloat16).to(tl.float32)
    dp, ds = _mxfp4_quant_op(d, BLOCK_K, BLOCK_M, 32)

    p_rows = offs_m[:, None].to(tl.int64) * (K // 2)
    s_rows = offs_m[:, None].to(tl.int64) * (K // 32)
    p_mask = row & (offs_p < K // 2)[None, :]
    s_mask = row & (offs_s < K // 32)[None, :]
    tl.store(p_ptr + p_rows + offs_p[None, :], xp, mask=p_mask)
    tl.store(p_ptr + p_rows + M * (K // 2) + offs_p[None, :], dp, mask=p_mask)
    tl.store(s_ptr + s_rows + offs_s[None, :], xs, mask=s_mask)
    tl.store(s_ptr + s_rows + M * (K // 32) + offs_s[None, :], ds, mask=s_mask)


def resq_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Stacked ``[Q(x); Q(x - dQ(Q(x)))]`` as (packed ``[2M, K/2]``, scale ``[2M, K/32]``)."""
    m, k = x.shape
    if x.stride(-1) != 1:
        x = x.contiguous()
    packed = torch.empty((2 * m, k // 2), dtype=torch.uint8, device=x.device)
    scale = torch.empty((2 * m, k // 32), dtype=torch.uint8, device=x.device)
    grid = (triton.cdiv(m, _BLOCK_M), triton.cdiv(k, _BLOCK_K))
    _resq_quant_kernel[grid](x, packed, scale, m, k, x.stride(0), BLOCK_M=_BLOCK_M, BLOCK_K=_BLOCK_K)
    return packed, scale


# ---------------------------------------------------------------------------
# Fused two-activation GEMM: main @ W + residual @ W with W read once.
# ---------------------------------------------------------------------------
from aiter.ops.triton._triton_kernels.common.pid_preprocessing import (
    pid_grid,
    remap_xcd,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_resq_gemm_repr = make_kernel_repr(
    "_resq_gemm_kernel",
    ["BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M",
     "num_warps", "num_stages", "cache_modifier"],
)


@triton.heuristics(
    {"EVEN_K": lambda args: (args["K"] % (args["BLOCK_SIZE_K"] // 2) == 0)}
)
@triton.jit(repr=_resq_gemm_repr)
def _resq_gemm_kernel(
    a_main_ptr, a_res_ptr, b_ptr, c_ptr,
    a_main_s_ptr, a_res_s_ptr, b_s_ptr,
    M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn,
    stride_cm, stride_cn,
    stride_asm, stride_ask, stride_bsn, stride_bsk,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
    EVEN_K: tl.constexpr,
    num_warps: tl.constexpr, num_stages: tl.constexpr,
    waves_per_eu: tl.constexpr, matrix_instr_nonkdim: tl.constexpr,
    cache_modifier: tl.constexpr, NUM_XCDS: tl.constexpr,
):
    """y = bf16(main @ W) + bf16(res @ W) with W loaded once per tile.

    Two fp32 accumulators keep the result bit-identical to the unfused path.
    """
    SG: tl.constexpr = 32
    pid = remap_xcd(tl.program_id(0), tl.cdiv(M, BLOCK_SIZE_M) * tl.cdiv(N, BLOCK_SIZE_N), NUM_XCDS=NUM_XCDS)
    pm, pn = pid_grid(pid, tl.cdiv(M, BLOCK_SIZE_M), tl.cdiv(N, BLOCK_SIZE_N), GROUP_SIZE_M=GROUP_SIZE_M)
    om = (pm * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    on = (pn * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    ok = tl.arange(0, BLOCK_SIZE_K // 2)
    a_m = a_main_ptr + om[:, None] * stride_am + ok[None, :] * stride_ak
    a_r = a_res_ptr + om[:, None] * stride_am + ok[None, :] * stride_ak
    bp = b_ptr + ok[:, None] * stride_bk + on[None, :] * stride_bn
    osk = tl.arange(0, BLOCK_SIZE_K // SG)
    a_ms = a_main_s_ptr + om[:, None] * stride_asm + osk[None, :] * stride_ask
    a_rs = a_res_s_ptr + om[:, None] * stride_asm + osk[None, :] * stride_ask
    b_sp = b_s_ptr + on[:, None] * stride_bsn + osk[None, :] * stride_bsk
    acc_m = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    acc_r = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for _ in range(tl.cdiv(K, BLOCK_SIZE_K // 2)):
        if EVEN_K:
            ams = tl.load(a_ms); ars = tl.load(a_rs)
            bs = tl.load(b_sp, cache_modifier=cache_modifier)
            am = tl.load(a_m); ar = tl.load(a_r)
            b = tl.load(bp, cache_modifier=cache_modifier)
        else:
            sm = osk[None, :] < (2 * K // SG - _ * (BLOCK_SIZE_K // SG))
            ams = tl.load(a_ms, mask=sm, other=127); ars = tl.load(a_rs, mask=sm, other=127)
            bs = tl.load(b_sp, mask=sm, other=127, cache_modifier=cache_modifier)
            km = ok[None, :] < K - _ * (BLOCK_SIZE_K // 2)
            am = tl.load(a_m, mask=km, other=0); ar = tl.load(a_r, mask=km, other=0)
            b = tl.load(bp, mask=ok[:, None] < K - _ * (BLOCK_SIZE_K // 2), other=0, cache_modifier=cache_modifier)
        acc_m = tl.dot_scaled(am, ams, "e2m1", b, bs, "e2m1", acc_m)
        acc_r = tl.dot_scaled(ar, ars, "e2m1", b, bs, "e2m1", acc_r)
        a_m += (BLOCK_SIZE_K // 2) * stride_ak; a_r += (BLOCK_SIZE_K // 2) * stride_ak
        bp += (BLOCK_SIZE_K // 2) * stride_bk
        a_ms += (BLOCK_SIZE_K // SG) * stride_ask; a_rs += (BLOCK_SIZE_K // SG) * stride_ask
        b_sp += (BLOCK_SIZE_K // SG) * stride_bsk
    c = (acc_m.to(tl.bfloat16).to(tl.float32) + acc_r.to(tl.bfloat16).to(tl.float32)).to(c_ptr.type.element_ty)
    co = c_ptr + (pm * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M))[:, None] * stride_cm + (pn * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))[None, :] * stride_cn
    tl.store(co, c, mask=((pm * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M))[:, None] < M) & ((pn * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))[None, :] < N))


def resq_gemm(
    a_main: torch.Tensor, a_res: torch.Tensor, w: torch.Tensor,
    a_main_s: torch.Tensor, a_res_s: torch.Tensor, w_s: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """y = bf16(main @ W) + bf16(res @ W) with W read once; bit-identical to the split path."""
    from aiter.ops.triton._triton_kernels.gemm.basic.gemm_afp4wfp4 import _get_config
    from aiter.ops.triton.utils.device_info import get_num_xcds

    M, Kp = a_main.shape; N = w.shape[0]
    base_cfg, _ = _get_config(M, N, Kp)
    cfg = dict(base_cfg)  # Never mutate AITER's cached config.
    cfg["BLOCK_SIZE_K"] = max(int(cfg.get("BLOCK_SIZE_K", 128)), 128)
    cfg["BLOCK_SIZE_M"] = min(int(cfg.get("BLOCK_SIZE_M", 32)), 64)
    cfg["BLOCK_SIZE_N"] = min(int(cfg.get("BLOCK_SIZE_N", 32)), 64)
    cfg["num_stages"] = 1
    _KEYS = ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M",
             "num_warps", "num_stages", "waves_per_eu", "matrix_instr_nonkdim", "cache_modifier")
    kw = {k: cfg[k] for k in _KEYS if k in cfg}

    # Pass the transposed strides; materializing W.T dominates small decode batches.
    wt = w.T
    a_main, a_res = a_main.contiguous(), a_res.contiguous()
    a_main_s, a_res_s = a_main_s.contiguous(), a_res_s.contiguous()
    y = torch.empty((M, N), dtype=dtype, device=a_main.device)
    grid = lambda META: (triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),)
    _resq_gemm_kernel[grid](
        a_main, a_res, wt, y,
        a_main_s, a_res_s, w_s,
        M, N, Kp,
        a_main.stride(0), a_main.stride(1), wt.stride(0), wt.stride(1),
        y.stride(0), y.stride(1),
        a_main_s.stride(0), a_main_s.stride(1), w_s.stride(0), w_s.stride(1),
        NUM_XCDS=get_num_xcds(), **kw,
    )
    return y
