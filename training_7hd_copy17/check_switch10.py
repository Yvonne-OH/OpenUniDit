from types import SimpleNamespace
import torch
from torch.utils.checkpoint import checkpoint
from check_combined185 import simulated_varlen
from optimizations.attn185 import wrap_attention,_active
from optimizations.tail4_185 import bind_tail
from optimizations.window185 import begin,counts
from optimizations.projection185 import _projection as up_mode
from down185 import _projection as down_mode
from switch10 import switch,choose

def test(mode,width,gas):
    gen=torch.Generator().manual_seed(185)
    def samples(*s):
        return torch.randn(*s,dtype=torch.bfloat16,generator=gen)
    def block():
        return SimpleNamespace(ff=torch.nn.Sequential(torch.nn.Linear(width,3*width,bias=False),
            torch.nn.SiLU(),torch.nn.Linear(3*width,width,bias=False)).bfloat16())
    model=SimpleNamespace(blocks=[block() for _ in range(4)],training=True,packed_dit=True,
        activation_checkpointing=True,_ac_block_ids=frozenset({0,2,3}))
    configure=bind_tail(model.blocks)
    select=switch(model)
    params=[p for b in model.blocks for p in b.ff.parameters()]
    originals=[l.forward for b in model.blocks for l in (b.ff[0],b.ff[2])]
    attn=wrap_attention(simulated_varlen)
    op=torch.ops.test185.forward_only.default
    data=[(samples(n,3,1,width),samples(n,width),samples(4,1,width),samples(n,width))
          for n in (13,29,16,7)[:gas]]
    def run(direction,n):
        configure(mode,model._ac_block_ids)
        ids=begin(model,3,op)
        assert select(direction,n,29,width=width,op=op)==ids[:n]
        cache=model._attention_cache
        for p in params:p.grad=None
        out=[]
        for z,skip,g,dy in data:
            z,skip,g=(v.detach().requires_grad_() for v in (z,skip,g))
            cu=torch.tensor([0,z.size(0)],dtype=torch.int32)
            x=skip
            for i,b in enumerate(model.blocks):
                def body(src,x,f,ff=b.ff):
                    q,k,v=src.unbind(1)
                    value=attn(q,k,v,cu,cu,18432,18432,deterministic=True).flatten(1)
                    return x+ff(value+x)*f
                x=(checkpoint(body,z,x,g[i],use_reentrant=False,context_fn=cache.contexts)
                   if i in ids else body(z,x,g[i]))
            x.backward(dy)
            out.extend([x.detach(),z.grad,skip.grad,g.grad])
        assert not counts(model,1,gas)['attn_bad']
        if n:assert cache.mm_saved==cache.mm_reused==gas*n
        if mode=='remat':assert configure.counts==[gas,gas]
        assert _active.get() is up_mode.get() is down_mode.get() is None
        assert all(p.grad is not None for p in params)
        return out+[p.grad.clone() for p in params]
    ref=run('up',0)
    for arm,n in [('up',1),('down',3),('down',2),('up',1),('up',0)]:
        for a,b in zip(ref,run(arm,n),strict=True):
            assert torch.isfinite(a).all() and torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
    assert originals==[l.forward for b in model.blocks for l in (b.ff[0],b.ff[2])]
    print('PASS mixed FFN and FA3 simulation',mode,gas,width)

for mode in ('tail','remat'):
    for gas in [2,4]:test(mode,128,gas)
for k in range(4):
    a=dict(k=k,b=(2,2,1,1)[k],keep=(6,8,7,24)[k],project=3 if k==3 else 0,room=True,
           free=10,peak=65,overlap=False,retry=0,fallback=0,mismatch=0)
    b=dict(a,overlap=True)
    def trial(x,y):return choose(k,x,y,a['keep'],a['project'])
    assert trial(a,b)>a['project']
    for key,value in [('free',5.25),('free',float('inf')),('peak',float('nan')),('peak',70),('retry',1),('fallback',1),('mismatch',1)]:
        assert trial(a,dict(b,**{key:value}))==trial(dict(a,**{key:value}),b)==0
    assert trial(dict(a,room=False),b)==0
    try:trial(b,b)
    except ValueError:pass
    else:raise AssertionError('unmatched control')
print('PASS memory and correctness gates')
