import torch
from check_combined185 import simulated_varlen,Mock
from parity10 import verify
def mock_dense(q,k,v,deterministic):
    assert q.size(0)==1 and deterministic
    return Mock.apply(*(t.flatten(0,1).flatten(1) for t in (q,k,v))).reshape_as(q)
state=torch.get_rng_state()
assert verify('cpu',simulated_varlen,mock_dense,torch.ops.test185.forward_only.default,2,64)==(4,18)
assert torch.equal(state,torch.get_rng_state())
print('PASS BF16 dense/varlen, strided/contiguous, 4 microsteps and 18 comparisons per arm on CPU mocks')
