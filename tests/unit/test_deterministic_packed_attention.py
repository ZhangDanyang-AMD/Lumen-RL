from types import ModuleType,SimpleNamespace
import sys
import pytest
import torch
from lumenrl.core.config import FSDPEngineConfig as UserFSDPConfig
from lumenrl.engine.training.config import FSDPEngineConfig
from lumenrl.engine.training import packing
from lumenrl.workers.actor_worker import LumenActorWorker
from lumenrl.engine.training.actor_worker import LumenActorWorker as LegacyActor


@pytest.mark.parametrize('config_class',[UserFSDPConfig,FSDPEngineConfig])
def test_default_and_bool_contract(config_class):
    assert config_class().deterministic_attention is False
    assert config_class(deterministic_attention=True).deterministic_attention is True
    with pytest.raises(ValueError):config_class(deterministic_attention='true')


@pytest.mark.parametrize('worker_class',[LumenActorWorker,LegacyActor])
def test_actor_forwards_only_explicit_fsdp_setting(worker_class):
    worker=object.__new__(worker_class)
    assert worker._build_engine_config('fsdp2',{},{}).get('deterministic_attention') is False
    cfg=worker._build_engine_config('fsdp2',{'fsdp_cfg':{'deterministic_attention':True}}, {})
    assert cfg['deterministic_attention'] is True and cfg['model_dtype']=='fp32'
    assert cfg['mixed_precision']=={'param_dtype':'bf16','reduce_dtype':'fp32'}


@pytest.mark.parametrize('enabled',[False,True])
def test_actual_packed_wrapper_passes_deterministic_before_autograd_context(monkeypatch,enabled):
    calls=[];fake=ModuleType('aiter')
    def attention(q,k,v,**kwargs):calls.append(kwargs);return q,torch.zeros(1)
    fake.flash_attn_varlen_func=attention;monkeypatch.setitem(sys.modules,'aiter',fake)
    module=torch.nn.Linear(1,1);packing.configure_packed_attention_determinism(module,enabled)
    q=torch.arange(24,dtype=torch.float32).reshape(1,4,3,2).requires_grad_();k=q[:,:2].detach();v=k.clone();cu=torch.tensor([0,3],dtype=torch.int32)
    packing.set_packing_context(cu,3)
    try:out,_=packing._varlen_attention_forward(module,q,k,v,None,dropout=0,scaling=.25)
    finally:packing.clear_packing_context()
    assert len(calls)==1 and calls[0]['deterministic'] is enabled and calls[0]['return_lse'] is True
    assert calls[0]['causal'] is True and calls[0]['softmax_scale']==.25 and calls[0]['dropout_p']==0
    assert torch.equal(out,q.transpose(1,2))


def test_model_local_setting_and_nonpacked_fallback_are_unchanged(monkeypatch):
    before=torch.are_deterministic_algorithms_enabled();a=torch.nn.Sequential(torch.nn.Linear(2,2));b=torch.nn.Sequential(torch.nn.Linear(2,2))
    packing.configure_packed_attention_determinism(a,True);packing.configure_packed_attention_determinism(b,False)
    assert a[0]._lumenrl_deterministic_attention is True and b[0]._lumenrl_deterministic_attention is False
    assert torch.are_deterministic_algorithms_enabled()==before
    calls=[];monkeypatch.setattr(packing,'_original_attn_fn',lambda *args,**kwargs:calls.append(kwargs) or ('original',None));packing.clear_packing_context()
    assert packing._varlen_attention_forward(a[0],torch.ones(1),torch.ones(1),torch.ones(1),None)==('original',None)
    assert 'deterministic' not in calls[0]
