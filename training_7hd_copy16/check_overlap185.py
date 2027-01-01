"""Exercise installed DeepSpeed bucket methods with CPU stand-ins for large buffers."""
import ast,importlib.util,pathlib,types,torch
from overlap185 import configure,allowance,verify_buffers
T=types.SimpleNamespace
path=pathlib.Path(importlib.util.find_spec('deepspeed').origin).parent/'runtime/zero/stage_1_and_2.py'
tree=ast.parse(path.read_text())
cls=next(c for c in tree.body if isinstance(c,ast.ClassDef) and c.name=='DeepSpeedZeroOptimizer')
fns=[f for f in cls.body if isinstance(f,ast.FunctionDef) and f.name in ('setup_buckets','_release_ipg_buffers')]
assert len(fns)==2
def fake_buffer(n,*,dtype,device):
    assert device=='cpu' and dtype==torch.bfloat16 and n==256000000
    data=torch.empty(1,dtype=dtype)
    return T(numel=lambda:n,dtype=dtype,data_ptr=data.data_ptr)
ns=dict(torch=T(empty=fake_buffer),get_accelerator=lambda:T(current_device_name=lambda:'cpu'))
exec(compile(ast.Module(body=fns,type_ignores=[]),str(path),'exec'),ns)
b=T(params=[],grads=[],buffer=[],elements=0)
z=T(micro_step_id=-1,ready_for_gradients=False,partition_gradients=True,contiguous_gradients=True,
    reduce_scatter=False,cpu_offload=False,reduction_stream=object(),dtype=torch.bfloat16,
    reduce_bucket_size=256000000,ipg_buckets={torch.bfloat16:b},grads_in_partition=None,
    previous_reduced_grads={},overlap_comm=False)
e=T(optimizer=z,zero_optimization_stage=lambda:2,micro_steps=0,gradient_accumulation_steps=lambda:4)
def reject(admit=True):
    try:configure(e,True,admitted=admit)
    except RuntimeError:return
    raise AssertionError("unsafe admission")
assert allowance(e,6.5,68) and not allowance(e,5.5,68) and not allowance(e,7,69.9)
reject(False)
e.micro_steps=1
reject()
e.micro_steps=0
for mode in [False,True,True,False]:
    configure(e,mode,admitted=True)
    for _ in range(4):
        ns['setup_buckets'](z)
        verify_buffers(e,mode)
        reject()
        ns['_release_ipg_buffers'](z)
        e.micro_steps+=1
assert not z.overlap_comm and z.micro_step_id==15
z.previous_reduced_grads={torch.bfloat16:[1]}
reject()
print("PASS 16 CPU microsteps ABBA single/double buffer, admission and dirty state rejection")
