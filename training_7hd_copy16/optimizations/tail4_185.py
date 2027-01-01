"""Isolated FFN trial: reconstruct just the saved SiLU output for linear backward."""
import torch
from torch import nn
from torch.nn import functional as F

def build_tail(ff, counts):
    if not (type(ff) is nn.Sequential and len(ff)==3 and
            type(ff[0]) is nn.Linear and type(ff[1]) is nn.SiLU and not ff[1].inplace
            and type(ff[2]) is nn.Linear and ff[2].bias is None
            and ff[0].out_features==ff[2].in_features and ff[2].weight.requires_grad):
        raise ValueError("unexpected FFN graph")
    def run(x):
        y=ff[0](x)
        a=ff[1](y)
        if not torch.is_grad_enabled() or not y.requires_grad:
            return ff[2](a)
        if y.ndim not in (2,3) or not y.is_contiguous() or not a.is_contiguous() or a.shape!=y.shape or a.dtype!=y.dtype:
            raise ValueError("expected contiguous packed FFN expansion")
        # Capture no forward graph or reference to a in the hook closures.
        source=y.detach()
        address=a.data_ptr()
        before=counts[0]
        def pack(t):
            replace=(t.data_ptr()==address and t.shape in (source.shape, (source.numel()//source.shape[-1],source.shape[-1]))
                     and t.dtype==source.dtype and t.device==source.device and t.is_contiguous())
            if replace:
                counts[0]+=1
                return True,source.view(t.shape),source._version
            u=t.detach()
            return False,u,u._version
        def unpack(state):
            replace,t,version=state
            if version!=t._version:
                raise RuntimeError('saved FFN tensor mutated')
            if not replace:return t
            if torch.is_grad_enabled():
                raise RuntimeError("only first-order gradients supported")
            counts[1]+=1
            return F.silu(t)
        with torch.autograd.graph.saved_tensors_hooks(pack,unpack):
            out=ff[2](a)
        if counts[0]!=before+1:raise RuntimeError("expected one saved activation")
        return out
    return run


def bind_tail(blocks):
    from .ac185 import bind_ffns
    ordinary=bind_ffns(blocks)
    counts=[0,0]
    def configure(mode,full_blocks):
        counts[:]=[0,0]
        if mode!='remat':
            return ordinary(mode,full_blocks)
        ordinary('none',full_blocks)
        n=0
        for i,block in enumerate(blocks):
            if i not in full_blocks:
                block.ff.forward=build_tail(block.ff,counts)
                n+=1
        if n==0:raise ValueError('no eligible FFN tails')
        return n
    configure.counts=counts
    return configure
