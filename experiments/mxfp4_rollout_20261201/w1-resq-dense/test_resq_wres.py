"""Single-GPU numerical check: w1_resq_wres helper vs validated control_forward.

Confirms:
 1. helper (main + resq_wres_residual) == control_forward native_resq_dense_wres
 2. ResQ+wres forward is closer to true BF16 than plain FP4 (quality gain)
 3. the detached-residual actor path keeps backward == plain-FP4 main gradient
"""
import os
os.environ.setdefault('LUMENRL_W1_LAST5', '1')
os.environ.setdefault('AMD_MXFP4_WEIGHT_GROUP_ROWS', '1')
os.environ.setdefault('AMD_NATIVE_FORWARD_HADAMARD', '0')
import torch
from w1_shared_recipe import quantize_weight, quantize_activation
from w1_resq_wres import decode_mxfp4, _fp4_gemm, resq_wres_residual, add_detached_residual


def main():
    dev = 'cuda'
    K, N, M = 4096, 4096, 128
    torch.manual_seed(0)
    W = (torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.02)
    x = (torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.5)

    pw, sw = quantize_weight(W)                      # packed FP4 weight

    # --- Reference: control_forward native_resq_dense_wres ---
    px, sx = quantize_activation(x)
    xd = decode_mxfp4(px, sx)
    main = _fp4_gemm(px, sx, pw, sw, N)
    delta = (x - xd).to(torch.bfloat16)
    pr, sr = quantize_activation(delta)
    act_corr = _fp4_gemm(pr, sr, pw, sw, N)
    w_decoded = decode_mxfp4(pw, sw)
    w_err = (W.float() - w_decoded.float()).to(torch.bfloat16)
    w_corr = torch.nn.functional.linear(xd, w_err)
    ref = (main.float() + act_corr.float() + w_corr.float()).to(torch.bfloat16)

    # --- Helper: main + resq_wres_residual ---
    helper_main = _fp4_gemm(px, sx, pw, sw, N)
    residual = resq_wres_residual(x, pw, sw, W)
    got = (helper_main.float() + residual.float()).to(torch.bfloat16)

    def rrmse(a, b):
        return float((a.float() - b.float()).norm() / b.float().norm())

    r_match = rrmse(got, ref)
    print(f'[1] helper vs control_forward reference rrmse = {r_match:.2e}')
    assert r_match < 3e-3, 'helper residual does not match validated recipe (beyond BF16 noise)'

    # --- Quality: closeness to true BF16 ---
    true_bf16 = torch.nn.functional.linear(x, W)
    rr_resqwres = rrmse(got, true_bf16)
    rr_plainfp4 = rrmse(main, true_bf16)
    print(f'[2] ResQ+wres vs true BF16 rrmse = {rr_resqwres:.4f}')
    print(f'    plain FP4 vs true BF16 rrmse = {rr_plainfp4:.4f}')
    assert rr_resqwres < rr_plainfp4, 'ResQ+wres should be closer to BF16 than plain FP4'
    print(f'    -> ResQ+wres reduces error by {100*(1-rr_resqwres/rr_plainfp4):.1f}% vs plain FP4')

    # --- Detached-residual actor path: forward == full, backward == main only ---
    # Use a plain differentiable BF16 linear as the main stand-in (the real actor
    # uses the MXFP4 Function with its own STE backward; here we only verify the
    # detached residual does not perturb whatever main's gradient is).
    W_dec = decode_mxfp4(pw, sw)
    xg = x.clone().requires_grad_(True)
    main_diff = torch.nn.functional.linear(xg, W_dec)
    y = add_detached_residual(main_diff, xg, W, pw, sw)
    y.sum().backward()
    xg2 = x.clone().requires_grad_(True)
    torch.nn.functional.linear(xg2, W_dec).sum().backward()
    g_match = rrmse(xg.grad, xg2.grad)
    print(f'[3] detached-residual backward vs main-only backward rrmse = {g_match:.2e}')
    assert g_match < 1e-6, 'detached residual leaked into backward'
    # also confirm forward value differs (residual actually added)
    fwd_diff = rrmse(y, main_diff)
    print(f'    forward differs from main-only by rrmse = {fwd_diff:.4f} (residual present)')

    # --- FP4 fast-path w_corr: quality vs BF16 variant and vs true BF16 ---
    from w1_resq_wres import quantize_weight_error_fp4, resq_wres_residual_fp4, _fp4_gemm as _g
    w_dec2 = decode_mxfp4(pw, sw)
    werr_bf16 = (W.float() - w_dec2.float()).to(torch.bfloat16)
    werr_p, werr_s = quantize_weight_error_fp4(werr_bf16)
    res_fp4 = resq_wres_residual_fp4(x, pw, sw, werr_p, werr_s)
    got_fp4 = (helper_main.float() + res_fp4.float()).to(torch.bfloat16)
    rr_fp4 = rrmse(got_fp4, true_bf16)
    print(f'[4] ResQ+wres(FP4 w_corr) vs true BF16 rrmse = {rr_fp4:.4f}')
    print(f'    ResQ+wres(BF16 w_corr) vs true BF16 rrmse = {rr_resqwres:.4f}')
    print(f'    plain FP4                 vs true BF16 rrmse = {rr_plainfp4:.4f}')
    print(f'    -> FP4 w_corr keeps {100*(rr_plainfp4-rr_fp4)/(rr_plainfp4-rr_resqwres):.0f}% '
          f'of the BF16-variant error reduction')

    # --- [5] Fused main+act_corr single GEMM == separate main + act_corr ---
    from w1_resq_wres import act_only_residual, main_plus_act_fused
    main_ref = _fp4_gemm(*quantize_activation(x), pw, sw, N)
    act_ref = act_only_residual(x, pw, sw, N)
    sep = (main_ref.float() + act_ref.float()).to(torch.bfloat16)
    fused = main_plus_act_fused(x, pw, sw, N)
    r_fused = rrmse(fused, sep)
    print(f'[5] fused main+act_corr vs separate rrmse = {r_fused:.2e}')
    assert r_fused < 1e-5, 'fused GEMM does not match separate main+act_corr'
    rr_dense = rrmse(sep, true_bf16)
    print(f'    ResQ dense (main+act_corr) vs true BF16 rrmse = {rr_dense:.4f} '
          f'(plain FP4 = {rr_plainfp4:.4f})')

    print('\nALL CHECKS PASSED: w1_resq_wres matches validated recipe, '
          'improves on plain FP4, keeps backward on the main path only, '
          'and the fused single-GEMM act path is numerically exact.')


if __name__ == '__main__':
    main()
