"""Preflight for a FUTURE allocated replay; no launch or allocation on import."""
import torch
from torch.utils.checkpoint import checkpoint
from .attn185 import AttentionCache, wrap_attention, fit_layers

def check_varlen(device, varlen, op=None, heads=30, dim=128):
    """Compare checkpointed varlen output, strided QKV gradients and an upstream
    trainable scale. Deterministic backward is for this check only.
    """
    device=torch.device(device)
    attn=wrap_attention(varlen)
    cache=AttentionCache(op)
    gen=torch.Generator(device=device).manual_seed(185)
    def rand(*shape):
        return torch.randn(*shape,device=device,dtype=torch.bfloat16,generator=gen)
    for i,sizes in enumerate([(127,65),(259,),(71,33,25)]):
        total=sum(sizes)
        offsets=torch.tensor([0,*sizes],device=device,dtype=torch.int32).cumsum(0,dtype=torch.int32)
        src=rand(total,3,heads,dim).requires_grad_()
        weight=rand(heads,dim).requires_grad_()
        dy=rand(total,heads,dim)
        def block(x,w):
            q,k,v=(x*w).unbind(1)
            return torch.nn.functional.silu(attn(q,k,v,offsets,offsets,18432,18432,deterministic=True))
        def evaluate(enabled):
            kw={'context_fn':cache.contexts} if enabled else {}
            y=checkpoint(block,src,weight,use_reentrant=False,**kw)
            return y.detach(),*torch.autograd.grad(y,(src,weight),dy)
        ref=evaluate(False)
        test=evaluate(True)
        for field,x,y in zip(('out','qkv','weight'),ref,test):
            if not torch.isfinite(x).all() or not torch.equal(x,y):
                raise AssertionError(('FA3 parity',field,sizes))
        if cache.saved!=i+1 or cache.reused!=i+1:
            raise AssertionError(('FA3 selective checkpoint misses',cache.saved,cache.reused))
    return cache.saved,cache.reused

def check_gpu(device):
    from flash_attn_interface import flash_attn_varlen_func
    if torch.device(device).type!='cuda':
        raise ValueError('Run on assigned workers only')
    return check_varlen(device,flash_attn_varlen_func)
