"""Isolated ZeRO-2 window policy. Switch only after a complete optimizer step.
No changes to bucket sizes, reduction order, gradient dtype or default config.
Caller must synchronize streams and agree on admission across all ranks.
"""
import math
import torch

def clean(engine):
    z=engine.optimizer
    if (engine.zero_optimization_stage()!=2 or not z.partition_gradients or
        not z.contiguous_gradients or z.reduce_scatter or z.cpu_offload or
        z.reduction_stream is None or z.dtype!=torch.bfloat16 or
        z.reduce_bucket_size!=256000000 or not z.ipg_buckets):
        raise RuntimeError("unsupported ZeRO-2 layout")
    if (engine.micro_steps != getattr(engine, "_completed185", 0) or
        z.ready_for_gradients or z.grads_in_partition is not None or
        any(b.buffer or b.params or b.grads or b.elements for b in z.ipg_buckets.values())
        or any(z.previous_reduced_grads.values())):
        raise RuntimeError("unfinished ZeRO-2 reduction")
    return z

def allowance(engine, min_free, max_alloc):
    z=clean(engine)
    delta=len(z.ipg_buckets)*z.reduce_bucket_size*2/(2**30)
    return (math.isfinite(min_free) and math.isfinite(max_alloc) and
            0<max_alloc<=70-1.25*delta and min_free>=5+1.25*delta)

def configure(engine, enabled, *, admitted):
    if type(enabled)!=bool or (enabled and admitted is not True):
        raise RuntimeError("missing global admission")
    z=clean(engine)
    z.overlap_comm=enabled

def verify_buffers(engine, enabled):
    z=engine.optimizer
    if z.overlap_comm!=enabled or not z.ready_for_gradients:
        raise RuntimeError("unexpected reduction mode")
    for b in z.ipg_buckets.values():
        if (len(b.buffer)!=1+int(enabled) or
            len({x.data_ptr() for x in b.buffer})!=len(b.buffer) or
            any(x.dtype!=torch.bfloat16 or x.numel()!=z.reduce_bucket_size for x in b.buffer)):
            raise RuntimeError("bad ZeRO-2 buffers")
