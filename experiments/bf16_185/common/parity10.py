"""Accumulated FFN/attention equivalence outside training, on the assigned device."""
import torch
from types import SimpleNamespace
from torch.utils.checkpoint import checkpoint
from optimizations.attn185 import wrap_attention
from optimizations.window185 import begin,counts
from switch10 import switch

def verify(device,varlen,dense,op=None,heads=30,dim=128):
    device=torch.device(device)
    w=heads*dim
    dtype=torch.bfloat16
    rng=torch.Generator(device=device).manual_seed(18510)
    def draw(*shape):
        return torch.randn(*shape,generator=rng,device=device,dtype=dtype)
    devices=[] if device.type=='cpu' else [device.index]
    with torch.random.fork_rng(devices=devices):
        ff=torch.nn.Sequential(torch.nn.Linear(w,3*w,bias=False),
                           torch.nn.SiLU(),torch.nn.Linear(3*w,w,bias=False)).to(device,dtype)
    model=SimpleNamespace(blocks=[SimpleNamespace(ff=ff)],training=True,activation_checkpointing=True,
                          packed_dit=True,_ac_block_ids=frozenset({0}))
    select=switch(model)
    data=[]
    for lengths in ((127,65),(259,),(71,33),(129,)):
        n=sum(lengths)
        cu=torch.tensor((0,*lengths),device=device,dtype=torch.int32).cumsum(0,dtype=torch.int32)
        data.append((draw(n,3,heads,dim),draw(n,w),draw(1,w),draw(n,w),cu))
    var,dns=wrap_attention(varlen),wrap_attention(dense)
    def evaluate(arm,num):
        begin(model,1,op)
        select(arm,num,259,width=w,op=op)
        cache=model._attention_cache
        ff.zero_grad(set_to_none=True)
        values=[]
        for i,(z,x,g,dy,cu) in enumerate(data):
            z,x,g=(v.detach().requires_grad_() for v in (z,x,g))
            def layer(src,skip,gate):
                q,k,v=src.unbind(1)
                if i>=2:q,k,v=[t.contiguous() for t in (q,k,v)]
                if i%2:
                    y=dns(q[None],k[None],v[None],deterministic=True).squeeze(0)
                else:
                    y=var(q,k,v,cu,cu,18432,18432,deterministic=True)
                return skip+ff(y.flatten(1))*gate
            y=checkpoint(layer,z,x,g,use_reentrant=False,context_fn=cache.contexts)
            y.backward(dy)
            values.extend([y.detach(),z.grad,x.grad,g.grad])
        if counts(model,1,4)['attn_bad'] or (num and (cache.mm_saved,cache.mm_reused)!=(4,4)):
            raise RuntimeError('incomplete reuse')
        return values+[p.grad.detach() for p in ff.parameters()]
    ref=evaluate('up',0)
    for arm in ('down','up'):
        trial=evaluate(arm,1)
        for a,b in zip(ref,trial,strict=True):
            if a.shape!=b.shape or not torch.isfinite(a).all() or not torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)):
                raise RuntimeError('projection parity mismatch',arm)
        del trial,a,b
    return len(data),len(ref)

def gpu_check(device):
    from flash_attn_interface import flash_attn_func,flash_attn_varlen_func
    device=torch.device(device)
    if device.type!='cuda' or device.index!=torch.cuda.current_device():raise ValueError('unassigned device')
    cpu,cuda=torch.get_rng_state(),torch.cuda.get_rng_state(device)
    result=verify(device,flash_attn_varlen_func,flash_attn_func)
    if not torch.equal(cpu,torch.get_rng_state()) or not torch.equal(cuda,torch.cuda.get_rng_state(device)):
        raise RuntimeError('parity modified RNG')
    return result
