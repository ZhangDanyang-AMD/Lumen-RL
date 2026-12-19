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
def _shuffled_scale_offsets(rows, cols, sn8):
    """Exact byte offset of ``shuffle_scale``: view(sm//32,2,16,sn//8,2,4).permute(0,3,5,2,4,1)."""
    r = rows[:, None].to(tl.int64)
    c = cols[None, :].to(tl.int64)
    d0 = r // 32
    d1 = (r // 16) & 1
    d2 = r & 15
    d3 = c // 8
    d4 = (c // 4) & 1
    d5 = c & 3
    return ((((d0 * sn8 + d3) * 4 + d5) * 16 + d2) * 2 + d4) * 2 + d1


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


@triton.jit
def _resq_quant_shuffled_kernel(
    x_ptr, p_ptr, s_shuf_ptr, s_raw_ptr, M, P_ROWS, K, SN8, stride_xm,
    N_ACT, PAD_BASE,
    WRITE_RAW: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    raw_pid = tl.program_id(0)
    offs_p = tl.program_id(1) * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
    offs_s = tl.program_id(1) * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32)
    p_cols_ok = (offs_p < K // 2)[None, :]
    s_cols_ok = (offs_s < K // 32)[None, :]

    if raw_pid < N_ACT:
        offs_m = raw_pid * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
        row = (offs_m < M)[:, None]
        x = tl.load(
            x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :],
            mask=row & (offs_k < K)[None, :], other=0.0,
        ).to(tl.float32)
        xp, xs = _mxfp4_quant_op(x, BLOCK_K, BLOCK_M, 32)
        d = (x - _e2m1_decode(xp, xs, BLOCK_M, BLOCK_K)).to(tl.bfloat16).to(tl.float32)
        dp, ds = _mxfp4_quant_op(d, BLOCK_K, BLOCK_M, 32)

        p_rows = offs_m[:, None].to(tl.int64) * (K // 2)
        p_mask = row & p_cols_ok
        s_mask = row & s_cols_ok
        tl.store(p_ptr + p_rows + offs_p[None, :], xp, mask=p_mask)
        tl.store(p_ptr + p_rows + M * (K // 2) + offs_p[None, :], dp, mask=p_mask)

        tl.store(s_shuf_ptr + _shuffled_scale_offsets(offs_m, offs_s, SN8), xs, mask=s_mask)
        tl.store(s_shuf_ptr + _shuffled_scale_offsets(offs_m + M, offs_s, SN8), ds, mask=s_mask)
        if WRITE_RAW:
            s_rows = offs_m[:, None].to(tl.int64) * (K // 32)
            tl.store(s_raw_ptr + s_rows + offs_s[None, :], xs, mask=s_mask)
    else:
        # Disjoint padding region: rows in [2*M, SM) are never written above.
        pad_pid = PAD_BASE + (raw_pid - N_ACT)
        pad_r = pad_pid * BLOCK_M + tl.arange(0, BLOCK_M)
        pad_s_mask = (pad_r >= 2 * M)[:, None] & s_cols_ok
        tl.store(
            s_shuf_ptr + _shuffled_scale_offsets(pad_r, offs_s, SN8),
            tl.full((BLOCK_M, BLOCK_K // 32), 0x7F, dtype=tl.uint8),
            mask=pad_s_mask,
        )
        if P_ROWS > 2 * M:
            pad_p_mask = ((pad_r >= 2 * M) & (pad_r < P_ROWS))[:, None] & p_cols_ok
            pad_p_off = pad_r[:, None].to(tl.int64) * (K // 2) + offs_p[None, :]
            tl.store(
                p_ptr + pad_p_off,
                tl.zeros((BLOCK_M, BLOCK_K // 2), dtype=tl.uint8),
                mask=pad_p_mask,
            )


@triton.jit
def _shuffle_scale_kernel(
    src_ptr, dst_ptr, M, Ks, stride_sm, stride_sk, SN8,
    BLOCK_M: tl.constexpr, BLOCK_S: tl.constexpr,
):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_s = tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)
    mask = (offs_m < M)[:, None] & (offs_s < Ks)[None, :]
    src_off = offs_m[:, None].to(tl.int64) * stride_sm + offs_s[None, :].to(tl.int64) * stride_sk
    val = tl.load(src_ptr + src_off, mask=mask, other=0x7F)
    tl.store(dst_ptr + _shuffled_scale_offsets(offs_m, offs_s, SN8), val, mask=mask)


def shuffle_scale_fast(src: torch.Tensor) -> torch.Tensor:
    """Single-kernel equivalent of ``aiter.ops.shuffle.shuffle_scale`` on uint8/e8m0 2D scales."""
    src_u8 = src.view(torch.uint8)
    m, ks = src_u8.shape
    sm = ((m + 255) // 256) * 256
    sn = ((ks + 7) // 8) * 8
    if m == sm and ks == sn:
        dst = torch.empty((sm, sn), dtype=torch.uint8, device=src.device)
    else:
        dst = torch.full((sm, sn), 0x7F, dtype=torch.uint8, device=src.device)
    grid = (triton.cdiv(m, 64), triton.cdiv(ks, 64))
    _shuffle_scale_kernel[grid](
        src_u8, dst, m, ks, src_u8.stride(0), src_u8.stride(1), sn // 8,
        BLOCK_M=64, BLOCK_S=64,
    )
    return dst.view(src.dtype)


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


def resq_quantize_preshuffled(
    x: torch.Tensor,
    *,
    pad_packed_32: bool = False,
    need_raw_main_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused ResQ quantize emitting preshuffled scales directly (0 extra shuffle kernels).

    For ``2*M < 32`` ``gemm_afp4wfp4_preshuffle`` expects un-shuffled ``[2*M, K/32]``
    scales, so we emit row-major directly. For ``2*M >= 32`` both ``gemm_afp4wfp4_preshuffle``
    and ``aiter.gemm_a4w4`` consume the ``(256, 8)``-padded preshuffled scale layout.
    """
    m, k = x.shape
    if x.stride(-1) != 1:
        x = x.contiguous()
    m2 = 2 * m
    ks = k // 32
    p_rows = ((m2 + 31) // 32) * 32 if pad_packed_32 else m2
    if m2 < 32 and not pad_packed_32:
        packed = torch.empty((m2, k // 2), dtype=torch.uint8, device=x.device)
        scale = torch.empty((m2, ks), dtype=torch.uint8, device=x.device)
        grid = (triton.cdiv(m, _BLOCK_M), triton.cdiv(k, _BLOCK_K))
        _resq_quant_kernel[grid](x, packed, scale, m, k, x.stride(0), BLOCK_M=_BLOCK_M, BLOCK_K=_BLOCK_K)
        return packed, scale, (scale[:m] if need_raw_main_scale else None)

    packed = torch.empty((p_rows, k // 2), dtype=torch.uint8, device=x.device)
    sm = ((m2 + 255) // 256) * 256
    sn = ((ks + 7) // 8) * 8
    n_act = triton.cdiv(m, _BLOCK_M)
    pad_base = m2 // _BLOCK_M
    if ks == sn:
        # Compact grid: launch only the active blocks [0, n_act) plus the <=8
        # padding blocks [pad_base, sm//32), skipping the idle middle half.
        scale_shuf = torch.empty((sm, sn), dtype=torch.uint8, device=x.device)
        n_pad = (sm // _BLOCK_M) - pad_base
        grid_m = n_act + n_pad
    else:
        if p_rows > m2:
            packed[m2:].zero_()
        scale_shuf = torch.full((sm, sn), 0x7F, dtype=torch.uint8, device=x.device)
        grid_m = n_act
    raw_s = torch.empty((m, ks), dtype=torch.uint8, device=x.device) if need_raw_main_scale else scale_shuf
    grid = (grid_m, triton.cdiv(k, _BLOCK_K))
    _resq_quant_shuffled_kernel[grid](
        x, packed, scale_shuf, raw_s, m, p_rows if ks == sn else m2, k, sn // 8, x.stride(0),
        n_act, pad_base,
        WRITE_RAW=need_raw_main_scale, BLOCK_M=_BLOCK_M, BLOCK_K=_BLOCK_K,
    )
    return packed, scale_shuf, (raw_s if need_raw_main_scale else None)


@triton.jit
def _pack_2way_pad_kernel(
    d0_ptr, d1_ptr, out_ptr, M, N0, N_TOT,
    s0_m, s1_m,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ok = cols < N_TOT
    if row >= M:
        tl.store(out_ptr + row * N_TOT + cols, tl.zeros((BLOCK_N,), dtype=tl.bfloat16), mask=c_ok)
        return
    in_0 = cols < N0
    v0 = tl.load(d0_ptr + row * s0_m + cols, mask=c_ok & in_0, other=0.0).to(tl.bfloat16)
    v1 = tl.load(d1_ptr + row * s1_m + (cols - N0), mask=c_ok & (~in_0), other=0.0).to(tl.bfloat16)
    tl.store(out_ptr + row * N_TOT + cols, tl.where(in_0, v0, v1), mask=c_ok)


@triton.jit
def _pack_3way_pad_kernel(
    d0_ptr, d1_ptr, d2_ptr, out_ptr, M, N0, N01, N_TOT,
    s0_m, s1_m, s2_m,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ok = cols < N_TOT
    if row >= M:
        tl.store(out_ptr + row * N_TOT + cols, tl.zeros((BLOCK_N,), dtype=tl.bfloat16), mask=c_ok)
        return
    in_0 = cols < N0
    in_1 = (cols >= N0) & (cols < N01)
    in_2 = cols >= N01
    v0 = tl.load(d0_ptr + row * s0_m + cols, mask=c_ok & in_0, other=0.0).to(tl.bfloat16)
    v1 = tl.load(d1_ptr + row * s1_m + (cols - N0), mask=c_ok & in_1, other=0.0).to(tl.bfloat16)
    v2 = tl.load(d2_ptr + row * s2_m + (cols - N01), mask=c_ok & in_2, other=0.0).to(tl.bfloat16)
    val = tl.where(in_0, v0, tl.where(in_1, v1, v2))
    tl.store(out_ptr + row * N_TOT + cols, val, mask=c_ok)


def pack_merged_dys_padded(dys: tuple[torch.Tensor, ...], sizes: tuple[int, ...], m: int, rows: int) -> torch.Tensor:
    """Single-kernel vectorized BF16 column concat + tail zero-padding for merged backward."""
    n_tot = sum(sizes)
    dev = dys[0].device
    if len(dys) == 2 and all(d.stride(-1) == 1 for d in dys):
        d0 = dys[0].reshape(m, sizes[0])
        d1 = dys[1].reshape(m, sizes[1])
        out = torch.empty((rows, n_tot), dtype=torch.bfloat16, device=dev)
        BN = 1024
        _pack_2way_pad_kernel[(rows, triton.cdiv(n_tot, BN))](
            d0, d1, out, m, sizes[0], n_tot, d0.stride(0), d1.stride(0), BLOCK_N=BN, num_warps=4,
        )
        return out
    if len(dys) == 3 and all(d.stride(-1) == 1 for d in dys):
        d0 = dys[0].reshape(m, sizes[0])
        d1 = dys[1].reshape(m, sizes[1])
        d2 = dys[2].reshape(m, sizes[2])
        out = torch.empty((rows, n_tot), dtype=torch.bfloat16, device=dev)
        BN = 1024
        _pack_3way_pad_kernel[(rows, triton.cdiv(n_tot, BN))](
            d0, d1, d2, out, m, sizes[0], sizes[0] + sizes[1], n_tot,
            d0.stride(0), d1.stride(0), d2.stride(0), BLOCK_N=BN, num_warps=4,
        )
        return out
    out = torch.empty((rows, n_tot), dtype=torch.bfloat16, device=dev)
    if rows > m:
        out[m:].zero_()
    col = 0
    for d, sz in zip(dys, sizes):
        out[:m, col : col + sz].copy_(d.reshape(m, sz))
        col += sz
    return out


from aiter.ops.triton._triton_kernels.common.pid_preprocessing import (
    pid_grid,
    remap_xcd,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr


# ---------------------------------------------------------------------------
# Fused Qwen3 RMSNorm & SwiGLU kernels for actor training
# ---------------------------------------------------------------------------


@triton.jit
def _rmsnorm_fwd_kernel(x_ptr, w_ptr, y_ptr, rstd_ptr, D, eps, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / D
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + row, rstd)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    y_norm = (x * rstd).to(y_ptr.type.element_ty)
    tl.store(y_ptr + row * D + cols, y_norm * w, mask=mask)


@triton.jit
def _rmsnorm_bwd_kernel(
    dy_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, dw_part_ptr,
    M, D, ROWS_PER_PROG: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * ROWS_PER_PROG
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    for i in range(ROWS_PER_PROG):
        row = (row_start + i).to(tl.int64)
        if row < M:
            x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row).to(tl.float32)
            x_hat = x * rstd
            y_norm_bf16 = x_hat.to(dx_ptr.type.element_ty).to(tl.float32)
            dw_acc += dy * y_norm_bf16
            g = dy * w
            c1 = tl.sum(g * x_hat, axis=0) / D
            dx = ((g - x_hat * c1) * rstd).to(dx_ptr.type.element_ty)
            tl.store(dx_ptr + row * D + cols, dx, mask=mask)

    tl.store(dw_part_ptr + pid.to(tl.int64) * D + cols, dw_acc, mask=mask)


class FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.contiguous().view(-1, orig_shape[-1])
        M, D = x2.shape
        y = torch.empty_like(x2)
        rstd = torch.empty(M, dtype=torch.float32, device=x.device)
        bd = triton.next_power_of_2(D)
        nw = 4 if bd <= 512 else 8
        _rmsnorm_fwd_kernel[(M,)](x2, weight, y, rstd, D, float(eps), BLOCK_D=bd, num_warps=nw)
        ctx.save_for_backward(x2, weight, rstd)
        ctx.orig_shape = orig_shape
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2, weight, rstd = ctx.saved_tensors
        M, D = x2.shape
        dy2 = dy.contiguous().view(M, D)
        dx = torch.empty_like(x2)
        bd = triton.next_power_of_2(D)
        nw = 4 if bd <= 512 else 8
        n_progs = min(M, 512)
        rows_per = triton.cdiv(M, n_progs)
        n_progs = triton.cdiv(M, rows_per)
        dw_part = torch.empty((n_progs, D), dtype=torch.float32, device=x2.device)
        _rmsnorm_bwd_kernel[(n_progs,)](
            dy2, x2, weight, rstd, dx, dw_part,
            M, D, ROWS_PER_PROG=rows_per, BLOCK_D=bd, num_warps=nw,
        )
        dw = dw_part.sum(dim=0).to(weight.dtype)
        return dx.view(ctx.orig_shape), dw, None


@triton.jit
def _swiglu_fwd_kernel(g_ptr, u_ptr, y_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=m, other=0.0)
    s = (g * tl.sigmoid(g)).to(y_ptr.type.element_ty)
    tl.store(y_ptr + offs, s * u, mask=m)


@triton.jit
def _swiglu_bwd_kernel(dy_ptr, g_ptr, u_ptr, dg_ptr, du_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    dy = tl.load(dy_ptr + offs, mask=m, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    s_bf16 = (g * sig).to(dg_ptr.type.element_ty).to(tl.float32)
    du = (dy * s_bf16).to(du_ptr.type.element_ty)
    dg = (dy * u * sig * (1.0 + g * (1.0 - sig))).to(dg_ptr.type.element_ty)
    tl.store(dg_ptr + offs, dg, mask=m)
    tl.store(du_ptr + offs, du, mask=m)


class FusedSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        g_c = gate.contiguous()
        u_c = up.contiguous()
        y = torch.empty_like(g_c)
        n = g_c.numel()
        _swiglu_fwd_kernel[(triton.cdiv(n, 1024),)](g_c, u_c, y, n, BLOCK=1024, num_warps=4)
        ctx.save_for_backward(g_c, u_c)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        g_c, u_c = ctx.saved_tensors
        dy_c = dy.contiguous()
        dg = torch.empty_like(g_c)
        du = torch.empty_like(u_c)
        n = g_c.numel()
        _swiglu_bwd_kernel[(triton.cdiv(n, 1024),)](dy_c, g_c, u_c, dg, du, n, BLOCK=1024, num_warps=4)
        return dg, du


@triton.jit
def _rope_half_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr,
    stride_xb, stride_xh, stride_xs, stride_xd,
    stride_cb, stride_cs, stride_cd,
    stride_ob, stride_oh, stride_os, stride_od,
    H: tl.constexpr, BLOCK_H: tl.constexpr, HALF_D: tl.constexpr, IS_BWD: tl.constexpr,
):
    pid_s = tl.program_id(0).to(tl.int64)
    pid_b = tl.program_id(1).to(tl.int64)
    offs_d = tl.arange(0, HALF_D)
    c_base = cos_ptr + pid_b * stride_cb + pid_s * stride_cs
    s_base = sin_ptr + pid_b * stride_cb + pid_s * stride_cs
    c1 = tl.load(c_base + offs_d * stride_cd)
    c2 = tl.load(c_base + (offs_d + HALF_D) * stride_cd)
    s1 = tl.load(s_base + offs_d * stride_cd)
    s2 = tl.load(s_base + (offs_d + HALF_D) * stride_cd)

    offs_h = tl.arange(0, BLOCK_H)[:, None]
    hm = offs_h < H
    x_base = x_ptr + pid_b * stride_xb + offs_h * stride_xh + pid_s * stride_xs
    o_base = out_ptr + pid_b * stride_ob + offs_h * stride_oh + pid_s * stride_os
    x1 = tl.load(x_base + offs_d[None, :] * stride_xd, mask=hm, other=0.0)
    x2 = tl.load(x_base + (offs_d[None, :] + HALF_D) * stride_xd, mask=hm, other=0.0)
    if IS_BWD:
        y1 = x1 * c1[None, :] + x2 * s2[None, :]
        y2 = x2 * c2[None, :] - x1 * s1[None, :]
    else:
        y1 = x1 * c1[None, :] - x2 * s1[None, :]
        y2 = x2 * c2[None, :] + x1 * s2[None, :]
    tl.store(o_base + offs_d[None, :] * stride_od, y1, mask=hm)
    tl.store(o_base + (offs_d[None, :] + HALF_D) * stride_od, y2, mask=hm)


def _launch_rope_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, is_bwd: bool) -> torch.Tensor:
    B, H, S, D = x.shape
    out = torch.empty((B, H, S, D), dtype=x.dtype, device=x.device)
    _rope_half_kernel[(S, B)](
        x, cos, sin, out,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        cos.stride(0), cos.stride(1), cos.stride(2),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        H=H, BLOCK_H=triton.next_power_of_2(H), HALF_D=D // 2, IS_BWD=is_bwd,
        num_warps=4,
    )
    return out


class FusedRoPEFn(torch.autograd.Function):
    """Fused Q/K Rotary Position Embedding (unsqueeze_dim=1, [B, H, S, D])."""

    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        cos_c = cos.to(q.dtype).contiguous()
        sin_c = sin.to(q.dtype).contiguous()
        q_out = _launch_rope_half(q, cos_c, sin_c, is_bwd=False)
        k_out = _launch_rope_half(k, cos_c, sin_c, is_bwd=False)
        ctx.save_for_backward(cos_c, sin_c)
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor):
        cos_c, sin_c = ctx.saved_tensors
        dq = _launch_rope_half(dq_out, cos_c, sin_c, is_bwd=True)
        dk = _launch_rope_half(dk_out, cos_c, sin_c, is_bwd=True)
        return dq, dk, None, None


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
    cfg, _ = _get_config(M, N, Kp)
    cfg["BLOCK_SIZE_K"] = max(int(cfg.get("BLOCK_SIZE_K", 128)), 128)
    cfg["BLOCK_SIZE_M"] = min(int(cfg.get("BLOCK_SIZE_M", 32)), 64)
    cfg["BLOCK_SIZE_N"] = min(int(cfg.get("BLOCK_SIZE_N", 32)), 64)
    cfg["num_stages"] = 1
    _KEYS = ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M",
             "num_warps", "num_stages", "waves_per_eu", "matrix_instr_nonkdim", "cache_modifier")
    kw = {k: cfg[k] for k in _KEYS if k in cfg}

    wt = w.T
    y = torch.empty((M, N), dtype=dtype, device=a_main.device)
    grid = lambda META: (triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),)
    _resq_gemm_kernel[grid](
        a_main.contiguous(), a_res.contiguous(), wt, y,
        a_main_s.contiguous(), a_res_s.contiguous(), w_s,
        M, N, Kp,
        a_main.stride(0), a_main.stride(1), wt.stride(0), wt.stride(1),
        y.stride(0), y.stride(1),
        a_main_s.stride(0), a_main_s.stride(1), w_s.stride(0), w_s.stride(1),
        NUM_XCDS=get_num_xcds(), **kw,
    )
    return y
