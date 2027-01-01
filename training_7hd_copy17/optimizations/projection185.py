"""Isolated experiment: reuse the first FFN projection on a subset of FA3-retained blocks."""
from contextlib import contextmanager
from contextvars import ContextVar
from math import isfinite
import torch
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts
from .attn185 import AttentionCache
from .window185 import TOKEN_LIMITS

_projection = ContextVar('projection185', default=None)

def budget(row):
    if any(row[k] for k in ('fallback','retry','mismatch')) or row['pipe']==1:
        return 0
    free, peak = row['free'],row['peak']
    if not (isfinite(free) and isfinite(peak) and 0<peak<=70 and free>6):return 0
    if not (row['b'] in (1,2,4) and row['k'] in range(4)
            and 0<row['keep']<=row['ac']<=36):return 0
    max_rows = row['b']*TOKEN_LIMITS[row['k']]
    gib_per_layer = max_rows*11520*2*1.35/2**30
    return max(0,min(row['keep'],int(min(free-6,70-peak)/gib_per_layer)))

class ProjectionCache(AttentionCache):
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
                if not (a.ndim==2 and 0<a.shape[0]<=self.rows and a.shape[1]==self.width
                        and b.shape==(self.width,3*self.width) and a.dtype==b.dtype==self.dtype):
                    raise RuntimeError('invalid first FFN projection',a.shape,b.shape,a.dtype,b.dtype,self.rows)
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
        linear=block.ff[0]
        if not (isinstance(linear,torch.nn.Linear) and linear.bias is None
                and linear.out_features==linear.in_features*3):
            raise RuntimeError('expected bias-free FFN expansion')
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
