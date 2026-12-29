import torch
from torch.utils.checkpoint import checkpoint
from optimizations.attn185 import AttentionCache,wrap_attention,fit_layers
torch.set_num_threads(1)
calls=[]
@torch.library.custom_op('test185::forward_only',mutates_args=(),device_types='cpu')
def dispatch(q:torch.Tensor,k:torch.Tensor,v:torch.Tensor)->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    calls.append(1)
    scores=q.float()@k.float().transpose(-1,-2)
    return ((scores.softmax(-1)@v.float()).to(q.dtype),scores.logsumexp(-1),q.new_empty(0),q.new_empty(0))
class Mock(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v):
        out,lse,*_=dispatch(q,k,v)
        ctx.save_for_backward(q,k,v,out,lse)
        return out
    @staticmethod
    def backward(ctx,grad):
        q,k,v,out,lse=ctx.saved_tensors
        p=(q.float()@k.float().T-lse[:,None]).exp()
        do=grad.float()
        ds=p*(do@v.float().T-(do*out.float()).sum(1,keepdim=True))
        return (ds@k.float()).to(q),(ds.T@q.float()).to(k),(p.T@do).to(v)
def simulated_varlen(q,k,v,oq,ok,mq,mk,deterministic):
    assert oq is ok and mq==mk==18432 and deterministic
    return Mock.apply(q.flatten(1),k.flatten(1),v.flatten(1)).view_as(q)
from optimizations.check_combined185 import check_combined
from optimizations.projection185 import ProjectionCache, _projection
from optimizations.attn185 import _active
state=torch.get_rng_state().clone()
assert check_combined('cpu',simulated_varlen,torch.ops.test185.forward_only.default,2,8)==(3,)*4
assert torch.equal(state,torch.get_rng_state())
assert _projection.get() is None and _active.get() is None
assert len(calls)==9,len(calls)
try:
    check_combined('cpu',simulated_varlen,torch.ops.aten.exp.default,2,8)
except AssertionError as e:
    assert 'missed reuse' in str(e)
else:raise AssertionError('operator mismatch accepted')
assert _projection.get() is None and _active.get() is None
assert torch.equal(state,torch.get_rng_state())
print('PASS simulated FA3 + projection, 3 combined shapes, 9 actual attention calls, no leaked modes or RNG changes, wrong op rejected')
