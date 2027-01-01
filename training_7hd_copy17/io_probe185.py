"""Aggregate warm-up probes only. No text, paths or image contents recorded."""
import resource
import time
import torch
from optimizations.probe185 import Sample as Base

class Sample(Base):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.shapes=[]

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        n=len(self.spans)
        out=super().__torch_dispatch__(func,types,args,kwargs)
        if len(self.spans)>n and self.spans[-1][0]=='gemm':
            offset=int(func._schema.name=='aten::addmm')
            key=func._schema.name
            for t in args[offset:offset+2]:
                key+=' '+str(t.dtype)+str(tuple(t.shape))+'/'+str(tuple(t.stride()))
            self.shapes.append((key,*self.spans[-1][1:]))
        return out

    def report(self):
        stats=super().report()
        shapes={}
        for key,a,b in self.shapes:
            pair=shapes.setdefault(key,[0,0.0])
            pair[0]+=1
            pair[1]+=a.elapsed_time(b)
        stats['gemm_shapes']={k:[n,round(ms,4)] for k,(n,ms) in shapes.items()}
        return stats

class InputProbe:
    def __init__(self):
        self.copies=[]
        self.token_ms=[]
        self.r0=resource.getrusage(resource.RUSAGE_SELF)
        self.begin=time.perf_counter()

    def ready(self,replay):
        self.setup_ms=(time.perf_counter()-self.begin)*1000
        r=resource.getrusage(resource.RUSAGE_SELF)
        self.setup_cpu_ms=((r.ru_utime-self.r0.ru_utime)+(r.ru_stime-self.r0.ru_stime))*1000
        self.major_faults=r.ru_majflt-self.r0.ru_majflt
        self.payload=sum(p['pixel_values'].nbytes for p in replay)
        self.pinned=sum(p['_pinned'].nbytes for p in replay if '_pinned' in p)

    def copy(self,start,host):
        end=torch.cuda.Event(enable_timing=True)
        end.record()
        self.copies.append((start,end,host.nbytes))

    def wrap(self,tokenize):
        def measured(*args,**kwargs):
            t=time.perf_counter()
            result=tokenize(*args,**kwargs)
            self.token_ms.append((time.perf_counter()-t)*1000)
            return result
        return measured

    def report(self):
        return dict(setup_ms=self.setup_ms,setup_cpu_ms=self.setup_cpu_ms,
                    setup_major_faults=self.major_faults,replay_bytes=self.payload,
                    pinned_bytes=self.pinned,token_ms=self.token_ms,
                    h2d_span_ms=[a.elapsed_time(b) for a,b,_ in self.copies],
                    h2d_bytes=[k for _,_,k in self.copies])
