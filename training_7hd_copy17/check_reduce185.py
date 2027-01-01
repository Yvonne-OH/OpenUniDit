"""CPU unit tests. No network, no CUDA, no replacement of any shared modules."""
from check_overlap185 import cls,ast,ns,z,e,b,T,torch
from reduce185 import ReductionAudit
class Clock:
    def __init__(self):self.stream=1
    def synchronize(self):pass
    def current_stream(self):return self.stream
    def Event(self,*,enable_timing):
        assert enable_timing
        return T(record=lambda s:None,elapsed_time=lambda b:0.5)

class Local:
    @staticmethod
    def get_world_size(group):return 16
    @staticmethod
    def all_reduce(t,group):
        assert group=="fake"
        t.mul_(16)

func=next(f for f in cls.body if isinstance(f,ast.FunctionDef) and f.name=='gradient_reduction_w_predivide')
scope={'dist':Local,'torch':torch}
exec(compile(ast.Module(body=[func],type_ignores=[]),'cpu_probe','exec'),scope)
class Opt:
    gradient_reduction_w_predivide=scope[func.name]
op=Opt()
op.__dict__.update(vars(z))
op.postscale_gradients=False
op.sequence_parallel_size=1
op.dp_process_group='fake'
op.previous_reduced_grads={}
op.bit16_groups=[[torch.nn.Parameter(torch.empty(31)),torch.nn.Parameter(torch.empty(47))]]
e.optimizer=op
e.global_steps=4
clock=Clock()
audit=ReductionAudit(e,cuda=clock)

def run(mode,fail=''):
    audit.start(mode,admitted=True,steps=36,key=0)
    for micro in range(144):
        ns['setup_buckets'](op)
        clock.stream=op.reduction_stream if mode and fail!='stream' else 1
        sizes=(31,47)
        if fail=='skip' and micro==123:sizes=(31,)
        if fail=='bucket' and micro==42:sizes=(30,48)
        if fail=='order' and micro==audit.probe:sizes=(47,31)
        for n in sizes:
            source=torch.arange(1,n+1,dtype=torch.bfloat16)
            x=source.clone()
            y=op.gradient_reduction_w_predivide(x,torch.bfloat16)
            assert x is y and torch.equal(x,source)
        clock.stream=1
        ns['_release_ipg_buffers'](op)
        audit.after_backward()
        e.micro_steps+=1
        if e.micro_steps%4==0:e.global_steps+=1
    if fail=='update':e.global_steps-=1
    r=audit.stop()
    assert r['comm_bad']==bool(fail),r
    assert not op.overlap_comm and 'gradient_reduction_w_predivide' not in vars(op)
    if not fail:
        assert r['comm_probe_ms']==1 and r['comm_calls']==288
        assert r['comm_elements']==r['comm_expected']==144*78
for mode in [False,True,True,False]:run(mode)
for why in ('stream','skip','bucket','order','update'):run(True,why)
print('PASS prescaled CPU stand-ins ABBA and five negative controls')
