"""In-process audit of the isolated DeepSpeed ZeRO-2 all-reduce path.

Record the original entry point without changing its inputs, return value or
stream. CUDA events only in one pre-timing microstep, never in measured steps.
Elapsed times are inclusive and must not be added to compute timings.
"""
import collections
import torch
from overlap185 import configure, clean, verify_buffers

class ReductionAudit:
    def __init__(self, engine, *, cuda=None):
        self.engine=engine
        self.z=clean(engine)
        if self.z.overlap_comm or self.z.postscale_gradients:
            raise RuntimeError("expected original prescaled ZeRO-2 with overlap off")
        self.cuda=torch.cuda if cuda is None else cuda
        self.default=self.cuda.current_stream()
        if self.default==self.z.reduction_stream:
            raise RuntimeError("missing independent stream")
        self.expected=sum(p.numel() for group in self.z.bit16_groups for p in group if p.requires_grad)
        if self.expected<=0:raise RuntimeError("no trainable parameters")
        self.refs={}
        self.active=False

    def start(self, enabled, *, admitted, steps, key):
        if self.active or steps<13 or self.z.overlap_comm:
            raise RuntimeError("unfinished audit or missing warmup")
        self.cuda.synchronize()
        configure(self.engine,enabled,admitted=admitted)
        self.mode=enabled
        self.key=key
        self.gas=self.engine.gradient_accumulation_steps()
        self.micro=0
        self.count=steps*self.gas
        self.probe=6*self.gas-1
        self.entries=[]
        self.sequence=[]
        self.timers=[]
        self.bad=False
        self.sizes=collections.Counter()
        self.start_steps=self.engine.global_steps
        self.start_micro=self.engine.micro_steps
        self.original=self.z.gradient_reduction_w_predivide
        self.old=self.z.__dict__.get('gradient_reduction_w_predivide')
        self.z.gradient_reduction_w_predivide=self.observe
        self.active=True

    def observe(self,tensor,communication_data_type):
        size=tensor.numel()
        if size==0:return self.original(tensor,communication_data_type)
        self.entries.append((size, str(communication_data_type)))
        sampling=self.micro==self.probe
        if sampling:
            if not self.timers:verify_buffers(self.engine,self.mode)
            stream=self.cuda.current_stream()
            self.bad |= stream!=(self.z.reduction_stream if self.mode else self.default)
            a,b=self.cuda.Event(enable_timing=True),self.cuda.Event(enable_timing=True)
            a.record(stream)
        result=self.original(tensor,communication_data_type)
        if sampling:
            b.record(stream)
            self.timers.append((a,b))
        return result

    def after_backward(self):
        if not self.active:raise RuntimeError("audit not started")
        self.bad |= sum(n for n,_ in self.entries)!=self.expected
        if self.micro==self.probe:self.sequence=list(self.entries)
        self.sizes.update(self.entries)
        self.entries.clear()
        self.micro+=1

    def stop(self):
        if not self.active:raise RuntimeError("double stop")
        self.cuda.synchronize()
        if self.old is None:del self.z.gradient_reduction_w_predivide
        else:self.z.gradient_reduction_w_predivide=self.old
        configure(self.engine,False,admitted=True)
        self.active=False
        self.bad |= bool(self.entries) or self.count!=self.micro or not self.timers
        self.bad |= self.engine.micro_steps-self.start_micro!=self.count
        self.bad |= self.engine.global_steps-self.start_steps!=self.count//self.gas
        self.bad |= len(self.timers)!=len(self.sequence)
        if not self.mode and self.key not in self.refs and not self.bad:
            self.refs[self.key]=self.sequence
        self.bad |= self.refs.get(self.key)!=self.sequence
        self.bad |= self.sizes!=collections.Counter({k:v*self.count for k,v in collections.Counter(self.sequence).items()})
        return dict(comm_bad=int(self.bad),overlap=self.mode,comm_micro=self.micro,
                    comm_calls=sum(self.sizes.values()),comm_elements=sum(n*v for (n,_),v in self.sizes.items()),
                    comm_expected=self.expected*self.count,comm_probe=self.sequence,
                    comm_probe_ms=sum(a.elapsed_time(b) for a,b in self.timers))
