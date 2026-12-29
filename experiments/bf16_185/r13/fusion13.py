"""Isolated operator probes. Never bind a candidate to the training model."""
import torch,triton
import triton.language as tl
from types import SimpleNamespace as NS
from models.fused_modulation import modulated_norm,_JointModulation
from models.fused_rope import packed_rope,_apply

@triton.jit
def _qk(X,W,C,S,O,R,STRIDE:tl.constexpr):
    row=tl.program_id(0)
    head=tl.arange(0,32)[:,None]
    j=tl.arange(0,64)[None,:]
    off=row*STRIDE+head*128+j
    a=tl.load(X+off,head<30,0.).to(tl.float32)
    b=tl.load(X+off+64,head<30,0.).to(tl.float32)
    rr=tl.rsqrt(tl.sum(a*a+b*b,axis=1)*(1./128.)+1.e-6)
    i=tl.arange(0,32)
    tl.store(R+row*30+i,rr,i<30)
    u=(a*rr[:,None]*tl.load(W+j).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    v=(b*rr[:,None]*tl.load(W+j+64).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    c=tl.load(C+row*128+j)
    s=tl.load(S+row*128+j)
    out=row*3840+head*128+j
    tl.store(O+out,u*c-v*s,head<30)
    tl.store(O+out+64,v*c+u*s,head<30)

@triton.jit
def _ada(X,W,A,B,D,E,Y,H,R,IDS,POS,VIS:tl.constexpr):
    i=tl.program_id(0)
    j=tl.arange(0,4096)
    off=i*3840+j
    t=tl.load(X+off,j<3840,0.).to(tl.float32)
    r=tl.rsqrt(tl.sum(t*t,axis=0)/3840.+1.e-6)
    tl.store(R+i,r)
    h=(t*r*tl.load(W+j,j<3840,0.).to(tl.float32)).to(tl.bfloat16)
    tl.store(H+off,h,j<3840)
    img=tl.load(POS+i)<VIS
    pos=tl.load(IDS+i)*3840+j
    scale=tl.load(tl.where(img,A,B)+pos,j<3840,0.)
    shift=tl.load(tl.where(img,D,E)+pos,j<3840,0.)
    tl.store(Y+off,h*(1.+scale)+shift,j<3840)

def backward(dy,x,r,w):
    return torch.ops.aten._fused_rms_norm_backward.default(dy.contiguous(),x.contiguous(),[x.size(-1)],r,w,[True,True])

class QK(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,w,z,c,s):
        out=[]
        rs=[]
        for x,b in ((q,w),(k,z)):
            assert x.stride()[1:]==(128,1) and x.shape[1:]==(30,128)
            o=torch.empty(x.shape,device=x.device,dtype=x.dtype)
            r=torch.empty((*x.shape[:-1],1),device=x.device,dtype=torch.float32)
            _qk[(len(x),)](x,b,c,s,o,r,x.stride(0),num_warps=8,enable_fp_fusion=False)
            rs.append(r);out.append(o)
        ctx.save_for_backward(q,k,w,z,c,s,*rs)
        return tuple(out)
    @staticmethod
    def backward(ctx,g,h):
        q,k,w,z,c,s,r,t=ctx.saved_tensors
        a,b=_apply(g,h,c,s,True)
        dq,dw=backward(a,q,r,w)
        dk,dz=backward(b,k,t,z)
        return dq,dk,dw,dz,None,None

class Ada(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,pack,*banks):
        assert x.shape[1]==3840 and all(t.is_contiguous() for t in (x,w,*banks))
        h,y=torch.empty_like(x),torch.empty_like(x)
        r=torch.empty((len(x),1),device=x.device,dtype=torch.float32)
        _ada[(len(x),)](x,w,*banks,y,h,r,pack.batch_ids,pack.positions,pack.visual,num_warps=8,enable_fp_fusion=False)
        ctx.pack=pack
        ctx.save_for_backward(x,w,r,h,*banks[:2])
        return y
    @staticmethod
    def backward(ctx,dy):
        x,w,r,h,a,b=ctx.saved_tensors
        sub=NS(saved_tensors=(h,a,b),pack=ctx.pack,gate=False)
        dh,_,_,*grads=_JointModulation.backward(sub,dy)
        dx,dw=backward(dh,x,r,w)
        return dx,dw,None,*grads

def compare(a,b):
    ret=[]
    for x,y in zip(a,b,strict=True):
        assert x.shape==y.shape and x.dtype==y.dtype==torch.bfloat16
        ret.append([int((x.contiguous().view(torch.int16)!=y.contiguous().view(torch.int16)).sum().item()),
                    float((x.float()-y.float()).abs().max().item())])
    return ret

def bench(run):
    a=run(False)
    b=run(True)
    errors=compare(a,b)
    del a,b
    ms=[]
    for trial in (False,True,True,False):
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(12):run(trial)
        end.record()
        end.synchronize()
        ms.append(start.elapsed_time(end)/12)
    return dict(diff=errors,ms=ms,exact=all(n==0 and e==0 for n,e in errors))

def case(device,visual,bs,kind):
    gen=torch.Generator(device=device).manual_seed(18513+visual)
    def rnd(*shape,grad=True):
        return torch.randn(*shape,generator=gen,device=device,dtype=torch.bfloat16,requires_grad=grad)
    sizes=[visual+t for t in (173,109)[:bs]]
    n=sum(sizes)
    if kind=='ada':
        offsets=torch.tensor([0,*sizes],dtype=torch.int32,device=device).cumsum(0,dtype=torch.int32)
        ids=torch.cat([torch.full((s,),i,device=device,dtype=torch.int32) for i,s in enumerate(sizes)])
        pack=NS(visual=visual,positions=torch.cat([torch.arange(s,device=device,dtype=torch.int32) for s in sizes]),
                batch_ids=ids,text_sizes=[s-visual for s in sizes],sequence=NS(offsets=offsets))
        x,w=rnd(n,3840),rnd(3840)
        banks=[rnd(bs,3840) for _ in range(4)]
        dy=rnd(n,3840,grad=False)
        def run(alt):
            y=Ada.apply(x,w,pack,*banks) if alt else modulated_norm(x,w,banks[:2],banks[2:],pack)
            return y.detach(),*torch.autograd.grad(y,(x,w,*banks),dy)
    else:
        assert kind=='qk'
        data=rnd(n,3,30,128)
        w,z=rnd(128),rnd(128)
        phase=torch.randn(n,64,device=device,generator=gen).repeat(1,2)
        c,s=phase.cos(),phase.sin()
        dy=[rnd(n,30,128,grad=False) for _ in range(2)]
        def run(alt):
            q,k,_=data.unbind(1)
            if alt:y=QK.apply(q,k,w,z,c,s)
            else:
                norm=lambda x,b:torch.nn.functional.rms_norm(x,(128,),b,1e-6)
                y=packed_rope(norm(q,w),norm(k,z),c,s)
            return *(v.detach() for v in y),*torch.autograd.grad(y,(data,w,z),dy)
    return bench(run)

def probe(device,rank):
    state=torch.cuda.get_rng_state(device)
    out={}
    for kind in ('qk','ada'):
        for visual,bs in ((3600,2),(4096,2),(8160,1),(16384,1)):
            key=kind+str(visual)
            try:
                out[key]=case(device,visual,bs,kind)
                torch.cuda.synchronize()
            except (torch.cuda.OutOfMemoryError,torch.AcceleratorError):
                raise
            except Exception as e:
                out[key]=dict(exact=False,unavailable=type(e).__name__)
            print('FUSION13',rank,key,out[key],flush=True)
    assert torch.equal(state,torch.cuda.get_rng_state(device))
    return out
