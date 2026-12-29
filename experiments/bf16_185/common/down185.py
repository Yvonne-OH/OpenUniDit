"""Isolated FFN down-projection retention for checkpointed FA3 blocks."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts
from optimizations.attn185 import AttentionCache

_projection = ContextVar('down185', default=None)

class DownCache(AttentionCache):
    def __init__(self,op=None, *, rows, width=3840, dtype=torch.bfloat16):
        super().__init__(op)
        self.rows,self.width,self.dtype=rows,width,dtype
        self.mm_saved=self.mm_reused=0
    def contexts(self):
        # Keep the FA3 and FFN modes separate. No Python dispatch over other modules.
        attn=super().contexts()
        def policy(ctx,op,*args,**kw):
            if op is torch.ops.aten.mm.default:
                a,b=args[:2]
                if not (a.ndim==2 and 0<a.shape[0]<=self.rows and a.shape[1]==3*self.width
                        and b.shape==(3*self.width,self.width) and a.dtype==b.dtype==self.dtype):
                    raise RuntimeError('invalid FFN down projection',a.shape,b.shape,a.dtype,b.dtype,self.rows)
                if ctx.is_recompute:self.mm_reused+=1
                else:self.mm_saved+=1
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE
        mm=create_selective_checkpoint_contexts(policy)
        @contextmanager
        def combined(a,m):
            with a:
                token=_projection.set(m)
                try:yield
                finally:_projection.reset(token)
        return tuple(combined(a,m) for a,m in zip(attn,mm))

def bind(model):
    originals=[]
    for block in model.blocks:
        linear=block.ff[2]
        if not (isinstance(linear,torch.nn.Linear) and linear.bias is None
                and linear.out_features*3==linear.in_features):
            raise RuntimeError('expected bias-free FFN contraction')
        originals.append((linear,linear.forward))
    def wrap(forward):
        def run(x):
            mode=_projection.get()
            if mode is None:return forward(x)
            with mode:return forward(x)
        return run
    def configure(count):
        ids=sorted(model._retain_attention_ids)
        if not (type(count) is int and 0<=count<=len(ids) and set(ids)<=model._ac_block_ids):
            raise ValueError('projection targets must be FA3-retained checkpoint blocks')
        selected=frozenset(ids[:count])
        for i,(linear,original) in enumerate(originals):
            linear.forward=wrap(original) if i in selected else original
        return tuple(sorted(selected))
    return configure
