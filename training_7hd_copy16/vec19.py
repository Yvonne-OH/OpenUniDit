import torch,triton
import triton.language as tl

@triton.jit
def _sum4(a,b,c,d,PAIR:tl.constexpr):
    if PAIR:
        return (a*a+b*b)+(c*c+d*d)
    return ((a*a+b*b)+c*c)+d*d

@triton.jit
def _parts(x):
    # [8,64] -> four columns for each group of four successive coordinates.
    even,odd=tl.split(tl.reshape(x,(8,16,2,2)))
    a,c=tl.split(even)
    b,d=tl.split(odd)
    return a,b,c,d

@triton.jit
def _vec(Q,K,WQ,WK,C,S,OQ,OK,RQ,RK,STRIDE:tl.constexpr):
    row=tl.program_id(0)
    tile=tl.program_id(1)
    head=(tile%4)*8+tl.arange(0,8)
    first=tile<4
    X=tl.where(first,Q,K)
    W=tl.where(first,WQ,WK)
    O=tl.where(first,OQ,OK)
    R=tl.where(first,RQ,RK)
    j=tl.arange(0,64)[None,:]
    ix=row*STRIDE+head[:,None]*128+j
    a=tl.load(X+ix,head[:,None]<30,0.).to(tl.float32)
    b=tl.load(X+ix+64,head[:,None]<30,0.).to(tl.float32)
    a0,a1,a2,a3=_parts(a)
    b0,b1,b2,b3=_parts(b)
    z=_sum4(a0,a1,a2,a3,False)+_sum4(b0,b1,b2,b3,False)
    l8,h8=tl.split(tl.permute(tl.reshape(z,(8,2,8)),(0,2,1)))
    l4,h4=tl.split(tl.permute(tl.reshape(l8+h8,(8,2,4)),(0,2,1)))
    l2,h2=tl.split(tl.permute(tl.reshape(l4+h4,(8,2,2)),(0,2,1)))
    l1,h1=tl.split(l2+h2)
    total=l1+h1
    r=tl.rsqrt(total*(1./128.)+1.e-6)
    h=head
    tl.store(R+row*30+h,r,h<30)
    u=(a*r[:,None]*tl.load(W+j).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    v=(b*r[:,None]*tl.load(W+j+64).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    c=tl.load(C+row*128+j)
    s=tl.load(S+row*128+j)
    iy=row*3840+h[:,None]*128+j
    tl.store(O+iy,u*c-v*s,h[:,None]<30)
    tl.store(O+iy+64,v*c+u*s,h[:,None]<30)

def forward_pair(q,k,w,z,c,s):
    assert q.is_cuda and 0<len(q)<=32768
    assert q.shape==k.shape==(len(q),30,128)
    assert q.stride()==k.stride() and q.stride() in ((11520,128,1),(3840,128,1))
    assert w.shape==z.shape==(128,) and c.shape==s.shape==(len(q),128)
    assert all(x.dtype==torch.bfloat16 for x in (q,k,w,z))
    assert c.dtype==s.dtype==torch.float32 and all(x.is_contiguous() for x in (w,z,c,s))
    assert all(x.device==q.device and x.data_ptr()%16==0 for x in (q,k,w,z,c,s))
    a,b=[torch.empty(q.shape,device=q.device,dtype=q.dtype) for _ in range(2)]
    r,t=[torch.empty((len(q),30,1),device=q.device,dtype=torch.float32) for _ in range(2)]
    _vec[(len(q),8)](q,k,w,z,c,s,a,b,r,t,q.stride(0),num_warps=1,enable_fp_fusion=False)
    return a,b,r,t

class Pair19(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,w,z,c,s,mode):
        assert mode==3
        a,b,r,t=forward_pair(q,k,w,z,c,s)
        ctx.save_for_backward(q,k,w,z,c,s,r,t)
        return a,b

    @staticmethod
    def backward(ctx,g,h):
        from norm15 import Fused
        return Fused.backward(ctx,g,h)

def probe19(device,rank):
    """Isolated microbench of vector pair vs mode3. Does not change training dispatch."""
    from norm15 import Fused,apply,delta
    from fusion13 import bench
    state=torch.cuda.get_rng_state(device)
    out={}
    for n in (7482,8474,8333,16557):
        for planar in (False,True):
            gen=torch.Generator(device=device).manual_seed(1851900+rank*100000+n)
            def rand(*shape,grad=True):
                return torch.randn(*shape,generator=gen,device=device,dtype=torch.bfloat16,requires_grad=grad)
            x=rand(3,n,30,128) if planar else rand(n,3,30,128)
            w,z=rand(128),rand(128)
            phase=torch.randn(n,64,device=device,generator=gen).repeat(1,2)
            c,s=phase.cos(),phase.sin()
            dy=[rand(n,30,128,grad=False) for _ in range(2)]
            def run(candidate):
                q,k,_=x.unbind(0 if planar else 1)
                y=(Pair19 if candidate else Fused).apply(q,k,w,z,c,s,3)
                return *(v.detach() for v in y),*torch.autograd.grad(y,(x,w,z),dy)
            with torch.no_grad():
                q,k,_=x.unbind(0 if planar else 1)
                a,b,r,t=forward_pair(q,k,w,z,c,s)
                f,u=apply(q,w,c,s,3)
                g,v=apply(k,z,c,s,3)
                errors=[delta(i,j) for i,j in ((a,f),(b,g),(r,u),(t,v))]
                del a,b,r,t,f,u,g,v,q,k
            if errors!=[[0,0.]]*4:raise ValueError('pair forward or rstd mismatch')
            with torch.enable_grad():
                result=bench(run)
            if not result['exact'] or result['diff']!=[[0,0.]]*5:raise ValueError('pair gradient mismatch')
            out[f'{n}_{int(planar)}']=dict(forward=errors,**result)
            del x,w,z,phase,c,s,dy,run
    assert torch.equal(state,torch.cuda.get_rng_state(device))
    return out
