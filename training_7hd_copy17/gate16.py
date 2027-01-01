"""P0 forward and backward FA3 validation, no installation in the trainer."""
from types import SimpleNamespace as NS
import torch
from diagnostic.qkv6.layout6 import split_projection,planar_attention
from diagnostic.qkv6.parity6 import exact
from models.packed_dit import SequenceLayout
from optimizations.attn185 import AttentionCache,wrap_attention
from optimizations.shape4_185 import attention,VISUAL
from torch.utils.checkpoint import checkpoint

def eligible(rows):
    # A validity result is mandatory for every shape and both gradient layouts.
    if set(rows)!=set(range(16)):return []
    answer=[]
    for m in (1,2,3):
        passed=0
        for n in (7482,8474,8333,16557):
            for layout in ('strided','planar'):
                for rank,p in rows.items():
                    f=p.get('forward',{}).get(f'{n}_{m}')
                    ref=p.get('forward',{}).get(f'{n}_0')
                    g=p.get('grad',{}).get(f'{n}_{m}_{layout}',{})
                    if ref!=[[0,0.]]*4 or f!=ref or not g.get('exact') or g.get('diff')!=[[0,0.]]*5:continue
                    passed+=1
        if passed==128:answer.append(m)
    return answer

def run_path(module,block,y,cos,sin,sequence,planar,mode,op):
    assert mode in (1,2,3) and block.heads==30 and block.fused_ops
    assert block.q_norm.eps==block.k_norm.eps==1e-6
    x=block.qkv(y)
    assert x.dtype==torch.bfloat16 and x.shape==(len(y),11520) and x.is_contiguous()
    if planar:q,k,v=split_projection(x,30)
    else:q,k,v=x.view(-1,3,30,128).unbind(1)
    del x
    q,k=op(q,k,block.q_norm.weight,block.k_norm.weight,cos[:,0].contiguous(),sin[:,0].contiguous(),mode)
    return sequence.attention(q,k,v,module._fa3_varlen if module._FA3 else None).flatten(1)

def check(device,module,sizes,kind,planar,mode,op):
    cuda=torch.device(device).type=='cuda'
    if cuda:assert module._FA3
    else:assert not module._FA3
    n=sum(sizes)
    gen=torch.Generator(device=device).manual_seed(185160+n)
    def rand(*dims,dtype=torch.bfloat16):
        return torch.randn(*dims,device=device,dtype=dtype,generator=gen)
    x=rand(n,11520).requires_grad_()
    w,z=rand(128).requires_grad_(),rand(128).requires_grad_()
    dy=rand(n,3840)
    phase=rand(n,1,64,dtype=torch.float32).repeat(1,1,2)
    c,s=phase.cos(),phase.sin()
    class Norm:
        eps=1e-6
        def __init__(self,w):self.weight=w
        def __call__(self,x):return torch.nn.functional.rms_norm(x,(128,),self.weight,self.eps)
    block=NS(qkv=lambda y:y,heads=30,fused_ops=True,q_norm=Norm(w),k_norm=Norm(z))
    layout=SequenceLayout.from_lengths(sizes,device,18432)
    def native(q,k,v,fn):
        return attention(q,k,v,sizes,layout.offsets,fn,module._fa3_func,kind)
    @wrap_attention
    def deterministic(q,k,v,fn):
        return attention(q,k,v,sizes,layout.offsets,fn,module._fa3_func,kind,deterministic=True)
    def route(a,seq,use):
        if use:return run_path(module,block,a,c,s,seq,planar,mode,op)
        if planar:return planar_attention(module,block,a,c,s,seq)
        return module._packed_attention(block,a,c,s,seq)
    if cuda:
        raw=NS(attention=native)
        with torch.no_grad():
            if not exact(route(x,raw,False),route(x,raw,True)):return 10
    seq=NS(attention=deterministic) if cuda else layout
    def one(use,save):
        def target(y):
            h=route(y,seq,use)
            return h,torch.nn.functional.silu(h)
        if save:
            cache=AttentionCache(None if cuda else torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default)
            a,b=checkpoint(target,x,use_reentrant=False,context_fn=cache.contexts)
        else:a,b=target(x)
        grads=torch.autograd.grad(b,(x,w,z),dy)
        if save:assert cache.saved==cache.reused==(1 if cuda else len(sizes))
        return (a.detach(),*grads)
    ref=one(False,False)
    for saved in (False,True):
        obs=one(True,saved)
        for j,(a,b) in enumerate(zip(ref,obs,strict=True)):
            if not exact(a,b):return 1+j+int(saved)*4
        del obs,a,b
    return 0

def gate(device,module,mode,rank):
    import torch.distributed as dist
    from norm15 import Fused
    assert dist.get_world_size()==16 and dist.get_rank()==rank and torch.device(device).type=='cuda'
    state=torch.cuda.get_rng_state(device)
    edges=(0,1,31,63,64,127,128,129,239,255,256,511,512,1023,2047,2048)
    codes=[]
    for k,bs in enumerate((2,2,1,1)):
        sizes=tuple(VISUAL[k]+edges[(rank+7*j)%16] for j in range(bs))
        status=check(device,module,sizes,'single' if k==3 else 'off',k in (1,2),mode,Fused.apply)
        codes.append(status)
    assert torch.equal(state,torch.cuda.get_rng_state(device))
    t=torch.tensor(codes,device=device,dtype=torch.int32)
    dist.all_reduce(t,op=dist.ReduceOp.MAX)
    return codes,t.tolist()


def rank_modes(rows):
    """Return mode recommendations per shape on the actual layout, no cross-layout averages."""
    import statistics as st,math
    modes=eligible(rows)
    winners={}
    for k,(n,l) in enumerate(((7482,'strided'),(8474,'planar'),(8333,'planar'),(16557,'strided'))):
        scores=[]
        for m in modes:
            samples=[p['grad'][f'{n}_{m}_{l}']['ms'] for p in rows.values()]
            if any(len(v)!=4 or not all(math.isfinite(t) and t>0 for t in v) for v in samples):continue
            dual=sum(b<a and c<d for a,b,c,d in samples)
            forward=st.median(b/a for a,b,c,d in samples)
            reverse=st.median(c/d for a,b,c,d in samples)
            if max(forward,reverse)<1.0 and dual>=12:
                scores.append((st.median((b+c)/(a+d) for a,b,c,d in samples),m))
        if scores:winners[k]=min(scores)[1]
    return winners

if __name__=='__main__':
    import json,sys
    from pathlib import Path
    from diagnostic.audit15 import audit,read_rows
    p=Path(sys.argv[1]).resolve()
    windows=read_rows(p,True)
    audit(windows,json.loads((p/'anchors.json').read_text()),True)
    probes={rank:r['norm15'] for rank,r in windows.get(0,{}).items()}
    print('qualified synthetic',eligible(probes),'candidate by shape',rank_modes(probes))

class TrialSwitch:
    """One process-local dispatch for the 36 replay blocks. Restore after every window."""
    def __init__(self,module,blocks,approved,op=None):
        self.module=module
        self.original=module._packed_attention
        self.targets=frozenset(id(b) for b in blocks)
        if len(self.targets)!=36:raise ValueError('expected exactly 36 blocks')
        self.approved=frozenset(approved)
        if not self.approved.issubset({0,1,2,3}):raise ValueError('unexpected resolution')
        if op is None:
            from norm15 import Fused
            op=Fused.apply
        self.op=op
        self.calls=self.fused_calls=0
        self.fused=self.planar=False
    def configure(self,planar,*,k=None,fused=False):
        if self.module._packed_attention not in (self.original,self.dispatch):raise RuntimeError('attention binding changed')
        if fused and (k not in self.approved or planar!=(k in (1,2))):raise RuntimeError('unverified Q/K route')
        self.planar=planar
        self.fused=fused
        self.calls=self.fused_calls=0
        self.module._packed_attention=self.dispatch if planar or fused else self.original
    def dispatch(self,block,y,cos,sin,sequence):
        if id(block) not in self.targets:return self.original(block,y,cos,sin,sequence)
        self.calls+=int(self.planar)
        if not self.fused:return planar_attention(self.module,block,y,cos,sin,sequence)
        self.fused_calls+=1
        return run_path(self.module,block,y,cos,sin,sequence,self.planar,3,self.op)
