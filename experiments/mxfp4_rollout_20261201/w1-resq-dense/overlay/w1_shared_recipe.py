"""Shared native W1/A1 Even RTN producers; dual weight axes are independent.

No GPU kernels here: normal and transposed operands use the same public AITER
quantizer. Actor backward remains Lumen's H16/SR path with the prepared W.T.
"""
import os
import functools

@functools.lru_cache(None)
def _probe():
    try:
        from aiter.ops.triton.quant import dynamic_mxfp4_quant
    except (ImportError,AttributeError) as e:
        raise RuntimeError('public AITER W1 quantizer unavailable') from e
    return dynamic_mxfp4_quant

def require_recipe():
    if os.environ.get('LUMENRL_W1_LAST5','0')!='1' or os.environ.get('AMD_MXFP4_WEIGHT_GROUP_ROWS','32')!='1':
        raise RuntimeError('W1 actor/sampler must both explicitly select the shared recipe')
    if os.environ.get('AMD_NATIVE_FORWARD_HADAMARD','0')!='0':raise RuntimeError('this W1 Last5 recipe has no forward rotation')

def quantize_activation(x):
    import torch
    if x.dtype!=torch.bfloat16 or x.ndim<2 or x.shape[-1]%32:raise ValueError('W1 activation requires BF16, K divisible32')
    p,s=_probe()(x.reshape(-1,x.shape[-1]).contiguous(),scaling_mode='even',use_sr=False)
    return p.view(torch.uint8).contiguous(),s.view(torch.uint8).contiguous()

def quantize_weight(w):
    require_recipe()
    if w.ndim!=2 or w.shape[0]%32:raise ValueError('Qwen W1 weight rows must align32')
    return quantize_activation(w)

def quantize_weight_dual(w,block_size=32,use_sr=False,shuffle_data=False):
    """Produce Q_row(W) and Q_row(W.T) from the same BF16 source, no SR draw."""
    if block_size!=32 or use_sr or shuffle_data:raise ValueError('shared W1 dual producer supports plain Even RTN only')
    p,s=quantize_weight(w)
    pt,st=quantize_weight(w.t().contiguous())
    if pt.shape!=(w.shape[1],w.shape[0]//2) or st.shape!=(w.shape[1],w.shape[0]//32):raise RuntimeError('independent DGrad weight axis geometry mismatch')
    p._mxfp4_wt_cached=(pt,st)
    p._w1_dual_shapes=(tuple(w.shape),tuple(pt.shape),tuple(st.shape))
    return p,s


def sampler_preflight(atom_root):
    """Attest the selected native recipe, without legacy W32 source hashes."""
    require_recipe()
    from pathlib import Path
    import atom.model_ops.linear as linear
    from lumenrl.engine.inference.atom_patch import quant_main
    from atom.rollout.weight_updater import WeightUpdaterMixin
    if not str(Path(linear.__file__).resolve()).startswith(str(Path(atom_root).resolve())+'/'):raise RuntimeError('unexpected ATOM import root')
    if not quant_main._INSTALLED or not linear.use_fp4_non_shuffle_triton_gemm() or linear.gemm_afp4wfp4 is None:raise RuntimeError('shared W1 native sampler dispatch not installed')
    if not getattr(WeightUpdaterMixin,'_lumen_mxfp4_2d_refit_installed',False):raise RuntimeError('shared W1 IPC refit producer not installed')
    return {'weight_group':[1,32],'activation_group':[1,32],'rounding':'Even/RTN','forward_hadamard':False,'sampler_attention':'native prefill/paged decode','refit_installed':True,'atom_root':str(Path(atom_root).resolve())}
