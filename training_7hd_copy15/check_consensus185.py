from types import SimpleNamespace as T
import torch
import consensus185 as c

def reject(fn,*args):
    try:fn(*args)
    except (ValueError,RuntimeError):return
    raise AssertionError("false pass")

vote=torch.tensor([[1,1,4,3,1,144,4,1,256000000]]*16)
assert c.decision(vote)
for rank in range(16):
    v=vote.clone()
    v[rank,1]=0
    assert not c.decision(v)
    for k in [0,2,3,4,5,6,7,8]:
        v=vote.clone()
        v[rank,k]+=1
        reject(c.decision,v)
print('PASS collective admission + 144 negative cases')

torch.manual_seed(10)
for dtype in (torch.bfloat16,torch.float32):
    x=torch.randn((16,513)).to(dtype)
    y=(x/16).sum(0).expand_as(x)
    s=torch.stack([x,y],dim=1).float()
    eps=torch.finfo(dtype).eps
    assert c.metrics(s,eps)['sample_bad']==0
    t=s.clone()
    t[15,1,21]+=0.01
    assert c.metrics(t,eps)['sample_bad']
    t=s.clone()
    t[:,1,21]+=1
    assert c.metrics(t,eps)['sample_bad']
    assert c.metrics(torch.zeros_like(s),eps)['sample_bad']
    t[3,1,21]=float('nan')
    reject(c.metrics,t,eps)
print('PASS sampled gradient check + rank divergence, wrong sum, zeros, NaN')

ema=T(updates=3,decay=.9999,shadow=[torch.randn(n) for n in [1,515,8192]])
engine=T(global_steps=4,optimizer=T(single_partition_of_fp32_groups=[torch.randn_like(v) for v in ema.shadow]))
before=c.ema_before(ema)
for avg,p in zip(ema.shadow,engine.optimizer.single_partition_of_fp32_groups):
    avg.lerp_(p,1-ema.decay)
ema.updates+=1
assert not c.ema_after(ema,engine,before).any()
ema.shadow[-1][0]+=1
engine.global_steps+=1
assert c.ema_after(ema,engine,before).all()
print('PASS EMA arithmetic, stale step and wrong shadow')
