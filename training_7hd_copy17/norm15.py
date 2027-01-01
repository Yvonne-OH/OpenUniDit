"""Isolated Q/K probe only. No optimizer, network, or training model mutation."""
import torch,triton
import triton.language as tl

@triton.jit
def _sum4(a,b,c,d,PAIR:tl.constexpr):
    if PAIR:
        return (a*a+b*b)+(c*c+d*d)
    return ((a*a+b*b)+c*c)+d*d

@triton.jit
def _normrot(X,W,C,S,O,R,REF,STRIDE:tl.constexpr,MODE:tl.constexpr):
    # Align each 4-wide vector with its partner in the opposite RoPE half.
    row=tl.program_id(0)
    h=tl.program_id(1)*8+tl.arange(0,8)
    g=tl.arange(0,16)
    ix=row*STRIDE+h[:,None]*128+4*g[None,:]
    a0=tl.load(X+ix,h[:,None]<30,0.).to(tl.float32)
    a1=tl.load(X+ix+1,h[:,None]<30,0.).to(tl.float32)
    a2=tl.load(X+ix+2,h[:,None]<30,0.).to(tl.float32)
    a3=tl.load(X+ix+3,h[:,None]<30,0.).to(tl.float32)
    b0=tl.load(X+ix+64,h[:,None]<30,0.).to(tl.float32)
    b1=tl.load(X+ix+65,h[:,None]<30,0.).to(tl.float32)
    b2=tl.load(X+ix+66,h[:,None]<30,0.).to(tl.float32)
    b3=tl.load(X+ix+67,h[:,None]<30,0.).to(tl.float32)
    if MODE==0:
        # Oracle is diagnostics-only, disambiguates reduction vs later rounding.
        r=tl.load(REF+row*30+h,h<30,0.)
    else:
        z=_sum4(a0,a1,a2,a3,MODE==2)+_sum4(b0,b1,b2,b3,MODE==2)
        if MODE==3:
            # Explicit XOR distances 8,4,2,1 after combining 16 in z.
            l8,h8=tl.split(tl.permute(tl.reshape(z,(8,2,8)),(0,2,1)))
            l4,h4=tl.split(tl.permute(tl.reshape(l8+h8,(8,2,4)),(0,2,1)))
            l2,h2=tl.split(tl.permute(tl.reshape(l4+h4,(8,2,2)),(0,2,1)))
            l1,h1=tl.split(l2+h2)
            total=l1+h1
        else:
            total=tl.sum(z,axis=1)
        r=tl.rsqrt(total*(1./128.)+1.e-6)
    tl.store(R+row*30+h,r,h<30)
    a=tl.reshape(tl.join(tl.join(a0,a2),tl.join(a1,a3)),(8,64))
    b=tl.reshape(tl.join(tl.join(b0,b2),tl.join(b1,b3)),(8,64))
    j=tl.arange(0,64)[None,:]
    u=(a*r[:,None]*tl.load(W+j).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    v=(b*r[:,None]*tl.load(W+j+64).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    c=tl.load(C+row*128+j)
    s=tl.load(S+row*128+j)
    iy=row*3840+h[:,None]*128+j
    tl.store(O+iy,u*c-v*s,h[:,None]<30)
    tl.store(O+iy+64,v*c+u*s,h[:,None]<30)

def apply(x,w,c,s,mode,ref=None):
    assert mode in (0,1,2,3) and (mode==0)==(ref is not None)
    assert x.is_cuda and x.ndim==3 and x.shape[1:]==(30,128) and x.stride()[1:]==(128,1)
    assert x.stride(0) in (3840,11520) and 0<len(x)<=32768
    assert w.shape==(128,) and x.dtype==w.dtype==torch.bfloat16
    assert c.shape==s.shape==(len(x),128) and c.dtype==s.dtype==torch.float32
    assert all(t.is_contiguous() and t.device==x.device for t in (c,s,w))
    out=torch.empty(x.shape,device=x.device,dtype=x.dtype)
    r=torch.empty((*x.shape[:-1],1),dtype=torch.float32,device=x.device)
    if ref is not None:
        assert ref.shape==r.shape and ref.device==r.device and ref.dtype==r.dtype and ref.is_contiguous()
    _normrot[(len(x),4)](x,w,c,s,out,r,ref if ref is not None else r,x.stride(0),mode,num_warps=1,enable_fp_fusion=False)
    return out,r

def delta(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    dt=torch.int16 if a.dtype==torch.bfloat16 else torch.int32
    return [int((a.contiguous().view(dt)!=b.contiguous().view(dt)).sum()),float((a.float()-b.float()).abs().max())]

@torch.no_grad()
def statistics15(device):
    from models.fused_rope import _apply
    state=torch.cuda.get_rng_state(device)
    results={}
    for n in (7482,8474,8333,16557):
        gen=torch.Generator(device=device).manual_seed(18515+n)
        def rand(*shape):
            return torch.randn(*shape,dtype=torch.bfloat16,device=device,generator=gen)
        q,k,_=rand(n,3,30,128).unbind(1)
        w,z=rand(128),rand(128)
        phase=torch.randn(n,64,device=device,generator=gen).repeat(1,2)
        c,s=phase.cos(),phase.sin()
        def ref(x,b):
            o,r=torch.ops.aten._fused_rms_norm.default(x,[128],b,1.e-6)
            assert delta(o,torch.nn.functional.rms_norm(x,(128,),b,1.e-6))[0]==0
            return o,r
        nq,rq=ref(q,w)
        nk,rk=ref(k,z)
        y,t=_apply(nq,nk,c,s,False)
        for mode in (0,1,2,3):
            ds=[]
            for x,b,o,r in ((q,w,y,rq),(k,z,t,rk)):
                a,p=apply(x,b,c,s,mode,r if mode==0 else None)
                ds.extend((delta(p,r),delta(a,o)))
                del a,p
            results[f'{n}_{mode}']=ds
        del q,k,nq,nk,y,t,x,o,_
    assert torch.equal(state,torch.cuda.get_rng_state(device))
    return results


class Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,w,z,c,s,mode):
        a,r=apply(q,w,c,s,mode)
        b,t=apply(k,z,c,s,mode)
        ctx.save_for_backward(q,k,w,z,c,s,r,t)
        return a,b
    @staticmethod
    def backward(ctx,g,h):
        from models.fused_rope import _apply
        from fusion13 import backward
        q,k,w,z,c,s,r,t=ctx.saved_tensors
        a,b=_apply(g,h,c,s,True)
        dq,dw=backward(a,q,r,w)
        dk,dz=backward(b,k,t,z)
        return dq,dk,dw,dz,None,None,None

@torch.enable_grad()
def grads(device,n,mode,layout,rank):
    from models.fused_rope import packed_rope
    from fusion13 import bench
    assert mode in (1,2,3)
    gen=torch.Generator(device=device).manual_seed(1851500+rank*100000+n)
    def rnd(*shape,grad=True):
        return torch.randn(*shape,dtype=torch.bfloat16,device=device,generator=gen,requires_grad=grad)
    data=rnd(n,3,30,128) if layout=='strided' else rnd(3,n,30,128)
    w,z=rnd(128),rnd(128)
    phase=torch.randn(n,64,device=device,generator=gen).repeat(1,2)
    c,s=phase.cos(),phase.sin()
    dy=[rnd(n,30,128,grad=False) for _ in range(2)]
    def run(alt):
        q,k,_=data.unbind(1 if layout=='strided' else 0)
        if alt:y=Fused.apply(q,k,w,z,c,s,mode)
        else:
            norm=lambda x,b:torch.nn.functional.rms_norm(x,(128,),b,1e-6)
            y=packed_rope(norm(q,w),norm(k,z),c,s)
        return *(v.detach() for v in y),*torch.autograd.grad(y,(data,w,z),dy)
    return bench(run)

def probe(device,rank):
    state=torch.cuda.get_rng_state(device)
    try:
        forward=statistics15(device)
        grad={}
        for mode in (1,2,3):
            if any(v!=[0,0.] for n in (7482,8474,8333,16557) for v in forward[f'{n}_{mode}']):continue
            for n in (7482,8474,8333,16557):
                for layout in ('strided','planar'):
                    grad[f'{n}_{mode}_{layout}']=grads(device,n,mode,layout,rank)
        torch.cuda.synchronize(device)
        result=dict(forward=forward,grad=grad)
    except (torch.cuda.OutOfMemoryError,torch.AcceleratorError):
        raise
    except Exception as e:
        result=dict(unavailable=type(e).__name__)
    assert torch.equal(state,torch.cuda.get_rng_state(device))
    return result
