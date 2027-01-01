"""Sample ATen dispatch spans on the current stream, outside timed updates.
Inclusive intervals, not kernel time. Excludes other streams and unobserved kernels.
"""
from collections import defaultdict
import torch
from torch.utils._python_dispatch import TorchDispatchMode

def category(name):
    if name.startswith('flash_attn_3::'):
        return 'fa3_bwd' if 'backward' in name else 'fa3_fwd'
    if name in ('aten::mm','aten::bmm','aten::addmm','aten::_scaled_mm'):
        return 'gemm'
    if 'rms_norm' in name:return 'rms'
    if name in ('aten::cat','aten::stack','aten::copy_','aten::clone','aten::index_select'):
        return 'layout'
    if name in ('aten::silu','aten::silu_backward'):return 'silu'
    return None

class Sample(TorchDispatchMode):
    def __init__(self,stream=None,event=None):
        super().__init__()
        self.stream=stream if stream is not None else torch.cuda.current_stream()
        self.event=event or (lambda:torch.cuda.Event(enable_timing=True))
        self.spans=[]
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        key=category(func._schema.name)
        if key is None or len(self.spans)>=4096:
            return func(*args,**(kwargs or {}))
        left,right=self.event(),self.event()
        left.record(self.stream)
        result=func(*args,**(kwargs or {}))
        right.record(self.stream)
        self.spans.append((key,left,right))
        return result
    def report(self):
        values=defaultdict(list)
        for key,a,b in self.spans:
            values[key].append(a.elapsed_time(b))
        return {k:[len(v),round(sum(v),4)] for k,v in values.items()}
