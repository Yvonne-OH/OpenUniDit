import torch,ast,inspect
from vec19 import Pair19,_vec
from norm15 import Fused
torch.manual_seed(18519)
for dtype in (torch.bfloat16,torch.float32):
 for n in (1,9,71):
    data=torch.randn(n,3,30,128,dtype=dtype)
    for q in (data[:,0],data[:,1],data[:,0].contiguous()):
        halves=q.float().chunk(2,-1)
        def parts(a):
            even,odd=a.reshape(n,30,16,2,2).unbind(-1)
            w,y=even.unbind(-1)
            x,z=odd.unbind(-1)
            return w,x,y,z
        def s4(a,b,c,d):return ((a*a+b*b)+c*c)+d*d
        def reduced(z):
            for d in (8,4,2,1):
                z=z[...,:d]+z[...,d:]
            return z
        for a in halves:
            assert all(torch.equal(t,a[...,i::4]) for i,t in enumerate(parts(a)))
        alt=reduced(sum(s4(*parts(a)) for a in halves))
        ref=reduced(sum(s4(*(a[...,j::4] for j in range(4))) for a in halves))
        assert torch.equal(alt.view(torch.int32),ref.view(torch.int32))
assert sorted((int(i<4),i%4*8+h) for i in range(8) for h in range(8) if i%4*8+h<30)==[(b,h) for b in (0,1) for h in range(30)]
print('CPU mapping, reduction order and masks passed')
