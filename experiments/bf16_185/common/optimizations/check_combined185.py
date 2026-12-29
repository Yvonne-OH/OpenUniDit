"""Isolated preflight. Compare retained attention + expansion with checkpoint recomputation."""
from types import SimpleNamespace
import torch
from torch.utils.checkpoint import checkpoint
from .attn185 import wrap_attention
from .projection185 import ProjectionCache, bind

def check_combined(device, varlen, op=None, heads=30, dim=128):
    device=torch.device(device)
    width=heads*dim
    cache=ProjectionCache(op,rows=259,width=width)
    attention=wrap_attention(varlen)
    gen=torch.Generator(device=device).manual_seed(185)
    def sample(*dims):
        return torch.randn(*dims, generator=gen, device=device, dtype=torch.bfloat16)
    # Do not consume training RNG or modify engine parameters.
    with torch.random.fork_rng(devices=[] if device.type=='cpu' else [device.index]):
        ff=torch.nn.Linear(width,3*width,bias=False,device=device,dtype=torch.bfloat16)
    model=SimpleNamespace(blocks=[SimpleNamespace(ff=[ff])],
                          _retain_attention_ids={0},_ac_block_ids={0})
    configure=bind(model)
    for i,sizes in enumerate(((127,65),(259,),(71,33,25)),1):
        n=sum(sizes)
        cu=torch.tensor([0,*sizes],device=device,dtype=torch.int32).cumsum(0,dtype=torch.int32)
        x=sample(n,3,heads,dim).requires_grad_()
        dy=sample(n,3*width)
        def block(src):
            q,k,v=src.unbind(1)
            a=attention(q,k,v,cu,cu,18432,18432,deterministic=True)
            return torch.nn.functional.silu(ff(a.reshape(n,width)))
        def evaluate(active):
            configure(int(active))
            kw={'context_fn':cache.contexts} if active else {}
            y=checkpoint(block,x,use_reentrant=False,**kw)
            return (y.detach(),*torch.autograd.grad(y,(x,ff.weight),dy))
        base=evaluate(False)
        trial=evaluate(True)
        for name,a,b in zip(('output','qkv_grad','ff_grad'),base,trial):
            if not torch.isfinite(a).all() or not torch.equal(a,b):
                raise AssertionError(('combined SAC parity',name,sizes))
        if (cache.saved,cache.reused,cache.mm_saved,cache.mm_reused)!=(i,)*4:
            raise AssertionError('combined SAC missed reuse')
        del base,trial,a,b
    configure(0)
    return (cache.saved,cache.reused,cache.mm_saved,cache.mm_reused)

def gpu_check(device):
    from flash_attn_interface import flash_attn_varlen_func
    device=torch.device(device)
    if device.type!='cuda' or device.index is None:
        raise ValueError('expected assigned CUDA rank device')
    return check_combined(device,flash_attn_varlen_func)
