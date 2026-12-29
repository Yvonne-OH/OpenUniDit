"""Check accumulated gradients and parameter hook order without training state changes."""
import torch
from torch import nn
from .tail4_185 import bind_tail

def check_accumulation(device):
    device=torch.device(device)
    gen=torch.Generator(device=device).manual_seed(185)
    devices=[] if device.type=="cpu" else [device.index]
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(185)
        block=nn.Module()
        # Construct test weights locally. Do not use or modify engine parameters.
        block.ff=nn.Sequential(nn.Linear(128,384,bias=False),nn.SiLU(),
                               nn.Linear(384,128,bias=False)).to(device,torch.bfloat16)
        setter=bind_tail([block])
        seen=[]
        handles=[p.register_hook(lambda g,i=i:seen.append(i)) for i,p in enumerate(block.parameters())]
        def sample(shape):
            return torch.randn(*shape,device=device,dtype=torch.bfloat16,generator=gen)
        def train(mode,inputs):
            seen.clear()
            block.zero_grad(set_to_none=True)
            assert setter(mode,set())==1
            outs=[]
            for inp,dy in inputs:
                x=inp.detach().requires_grad_(True)
                y=block.ff(x)
                y.backward(dy)
                outs.extend((y.detach(),x.grad))
            expected=len(inputs) if mode=='remat' else 0
            assert setter.counts==[expected,expected]
            assert len(seen)==2*len(inputs)
            return list(seen),outs+[p.grad for p in block.parameters()]
        try:
            for gas in (2,4):
                for shape in [(257,128),(4//gas,129,128)]:
                    inputs=[(sample(shape),sample(shape)) for _ in range(gas)]
                    order,base=train('tail',inputs)
                    actual,trial=train('remat',inputs)
                    assert order==actual
                    for a,b in zip(base,trial):
                        if not torch.isfinite(a).all() or not torch.equal(a,b):
                            raise AssertionError(('FFN remat parity',gas,shape))
        finally:
            for h in handles:h.remove()
            setter('none',set())
    return 4
