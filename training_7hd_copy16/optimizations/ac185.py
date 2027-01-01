"""Activation lifetime experiments for the isolated 16 GPU replay only."""
from torch import nn
from torch.utils.checkpoint import checkpoint

def bind_ffns(blocks):
    originals = []
    for block in blocks:
        ff = block.ff
        assert type(ff) is nn.Sequential and len(ff)==3
        assert isinstance(ff[0], nn.Linear) and isinstance(ff[1],nn.SiLU)
        assert isinstance(ff[2], nn.Linear) and not ff[1].inplace
        originals.append((ff,ff.forward))

    def tail(ff):
        # Only reconstruct SiLU's output. Non-reentrant checkpoint stops
        # when the last saved value for backward has been reconstructed.
        def run(y):
            return ff[2](ff[1](y))
        def forward(x):
            return checkpoint(run,ff[0](x),use_reentrant=False,preserve_rng_state=False)
        return forward

    def whole(original):
        def forward(x):
            return checkpoint(original,x,use_reentrant=False,preserve_rng_state=False)
        return forward

    def set_mode(mode,full_blocks):
        assert mode in ("none","tail","ff")
        for i,(ff,original) in enumerate(originals):
            if i in full_blocks or mode=="none":
                ff.forward=original
            elif mode=="tail":
                ff.forward=tail(ff)
            else:
                ff.forward=whole(original)
        return 0 if mode=="none" else len(originals)-len(full_blocks)
    return set_mode

def check(device):
    import torch
    with torch.random.fork_rng(devices=[] if device.type=='cpu' else [device.index]):
        torch.random.default_generator.manual_seed(185)
        for dtype in (torch.float32,torch.bfloat16):
            block=nn.Module()
            block.ff=nn.Sequential(nn.Linear(128,384,bias=False),nn.SiLU(),nn.Linear(384,128,bias=False)).to(device,dtype)
            mode=bind_ffns([block])
            x=torch.randn(257,128).to(device,dtype).requires_grad_()
            grad=torch.randn(257,128).to(device,dtype)
            def calc(m):
                mode(m,set())
                out=block.ff(x)
                return (out.detach(), *torch.autograd.grad(out,(x,*block.parameters()),grad))
            ref=calc('none')
            for m in ('tail','ff','none'):
                assert all(torch.equal(a,b) for a,b in zip(ref,calc(m))), (m,dtype)
    print('FFN_PARITY_OK',device,flush=True)

if __name__=='__main__':
    import torch
    torch.set_num_threads(1)
    check(torch.device('cpu'))
