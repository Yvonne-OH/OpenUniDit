"""Scoped non-reentrant checkpoint policy for the isolated replay.
Keep only one FlashAttention call per selected block, no state across steps.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import torch
from torch.utils.checkpoint import create_selective_checkpoint_contexts

_active = ContextVar("attn185_scope",default=None)

class AttentionCache:
    def __init__(self, op=None):
        self.op = op if op is not None else torch.ops.flash_attn_3._flash_attn_forward.default
        self.saved = self.reused = 0

    def contexts(self):
        from torch.utils.checkpoint import CheckpointPolicy
        # One fresh cache per checkpoint invocation, including accumulation.
        def policy(ctx,func,*args,**kwargs):
            if func is self.op:
                limit=getattr(self,'max_rows',None)
                if limit is not None:
                    q=args[0]
                    if (q.ndim!=3 or q.shape[0]>limit or q.shape[1:]!=(30,128)
                            or q.dtype!=torch.bfloat16):
                        raise RuntimeError('unexpected packed query size in retention trial')
                if ctx.is_recompute:self.reused += 1
                else:self.saved += 1
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE
        modes = create_selective_checkpoint_contexts(policy)
        @contextmanager
        def activate(mode):
            token = _active.set(mode)
            try:yield
            finally:_active.reset(token)
        return tuple(activate(m) for m in modes)

def wrap_attention(fn):
    # Call this only for the DiT varlen function. Do not place Qwen or the
    # entire transformer under a Python dispatch mode.
    def scoped(*args,**kwargs):
        mode = _active.get()
        if mode is None:return fn(*args,**kwargs)
        with mode:return fn(*args,**kwargs)
    return scoped

def fit_layers(active_ids, free_gib, peak_gib, max_tokens, width=3840, heads=30):
    # Single split, BF16 output plus FP32 log-sum-exp. Leave another GiB
    # above the normal reserve and allow 25% for allocation granularity.
    cost=(width*2+heads*4)*max_tokens*1.25/(1024**3)
    assert cost>0
    n=max(0,min(len(active_ids),int(min(free_gib-6,70-peak_gib)/cost)))
    return frozenset(sorted(active_ids)[:n])
