"""Run on already assigned ranks only, outside training timing and before eligibility."""
from types import SimpleNamespace
import torch
from torch.utils.checkpoint import checkpoint
from optimizations.attn185 import AttentionCache,wrap_attention
from optimizations.shape4_185 import attention,route_name,VISUAL
from models.packed_dit import SequenceLayout
from .layout6 import planar_attention

def exact(x,y):
    return (x.shape==y.shape and x.dtype==y.dtype and torch.isfinite(x).all().item() and
            torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8)))

def check_path(device,module,sizes,kind,heads=30):
    """Start from identical linear output. Include Q/K norm weight gradients."""
    device=torch.device(device)
    cuda=device.type=='cuda'
    if cuda and (not module._FA3 or heads!=30):raise RuntimeError('unexpected GPU route')
    n=sum(sizes)
    gen=torch.Generator(device=device).manual_seed(6185+n)
    def rand(*shape,dtype=torch.bfloat16):
        return torch.randn(*shape,device=device,dtype=dtype,generator=gen)
    src=rand(n,3*128*heads).requires_grad_()
    dy=rand(n,128*heads)
    phase=rand(n,1,64,dtype=torch.float32).repeat(1,1,2)
    cos,sin=phase.cos(),phase.sin()
    qw=rand(128).requires_grad_()
    kw=rand(128).requires_grad_()
    def norm(w):
        return lambda x:torch.nn.functional.rms_norm(x,(128,),w,1e-6)
    block=SimpleNamespace(heads=heads,qkv=lambda y:y,q_norm=norm(qw),k_norm=norm(kw),fused_ops=True)
    layout=SequenceLayout.from_lengths(sizes,device,18432)
    if cuda:
        @wrap_attention
        def fa(q,k,v,varlen):
            return attention(q,k,v,sizes,layout.offsets,varlen,module._fa3_func,kind,deterministic=True)
        seq=SimpleNamespace(attention=fa)
        op=None
    else:
        seq=layout
        op=torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default
    cache=AttentionCache(op)
    def run(alt,save):
        def path(x):
            if alt:return planar_attention(module,block,x,cos,sin,seq)
            return module._packed_attention(block,x,cos,sin,seq)
        if save:
            # Force reconstruction through attention, including selective cache retrieval.
            def target(x):
                z=path(x)
                return z,torch.nn.functional.silu(z)
            y,t=checkpoint(target,src,use_reentrant=False,context_fn=cache.contexts)
        else:
            y=path(src)
            t=torch.nn.functional.silu(y)
        return (y.detach(),*torch.autograd.grad(t,(src,qw,kw),dy))
    if cuda:
        # Also check native default forward flags without deterministic override.
        with torch.no_grad():
            def default(q,k,v,varlen):
                return attention(q,k,v,sizes,layout.offsets,varlen,module._fa3_func,kind)
            native=SimpleNamespace(attention=default)
            if not exact(module._packed_attention(block,src,cos,sin,native),
                         planar_attention(module,block,src,cos,sin,native)):return 10
    ref=run(False,False)
    for saved in (False,True):
        alt=run(True,saved)
        for i,(x,y) in enumerate(zip(ref,alt,strict=True)):
            if not exact(x,y):return 1+i+4*int(saved)
        del x,y,alt
    expected=1 if cuda else len(sizes)
    return 0 if cache.saved==cache.reused==expected else 9

def gate(device,module,refs,routes,rank):
    from torch import distributed as dist
    if torch.device(device).type!='cuda' or dist.get_world_size()<16 or dist.get_world_size()%8:
        raise RuntimeError('assigned ranks only')
    edges=(0,1,31,63,64,127,128,129,239,255,256,511,512,1023,2047,2048)
    accepted=[]
    for k in range(4):
        r=refs[str(k)]
        bs=r[0]
        kind=route_name(k,bs) if r[6] and routes[k] else 'off'
        sizes=tuple(VISUAL[k]+edges[(rank+7*j)%16] for j in range(bs))
        status=check_path(device,module,sizes,kind)
        code=torch.tensor(status,device=device,dtype=torch.int32)
        dist.all_reduce(code,op=dist.ReduceOp.MAX)
        worst=int(code.item())
        print('QKV_PARITY',rank,k,kind,sizes,status,worst,flush=True)
        accepted.append(worst==0)
    return accepted
