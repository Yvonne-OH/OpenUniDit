"""Isolated FA3 launch trial. No token movement, padding, or regrouping."""
from .attn185 import wrap_attention
from .projection185 import ProjectionCache
from .window185 import TOKEN_LIMITS
import torch
from torch.utils.checkpoint import checkpoint

VISUAL=(3600,4096,8160,16384)
BOUND=18432

def route_name(k,b):
    if b==1:return 'single'
    if b==2 and k in (0,1):return 'tight'
    return 'off'

def attention(q,k,v,lengths,offsets,varlen,dense,kind,**kwargs):
    if kind=='single':
        if len(lengths)!=1 or lengths[0]!=q.shape[0]:raise ValueError('not a singleton')
        return dense(q.unsqueeze(0),k.unsqueeze(0),v.unsqueeze(0),**kwargs).squeeze(0)
    if kind=='tight':
        # Round the host lengths already owned by the layout. Never read CUDA offsets.
        bound=(max(lengths)+127)//128*128
        if not 0<bound<BOUND:raise ValueError('invalid bound')
    elif kind=='off':bound=BOUND
    else:raise ValueError('invalid FA3 trial')
    return varlen(q,k,v,offsets,offsets,bound,bound,**kwargs)

class Router:
    def __init__(self,layout_type,model_module):
        self.cls=layout_type
        self.base=layout_type.attention
        self.module=model_module
        self.configure(None)
    def configure(self,k,b=None):
        self.calls=0
        self.lo=BOUND
        self.hi=0
        self.cls.attention=self.base
        self.kind='off'
        if k is None:return
        self.kind=route_name(k,b)
        if self.kind=='off':raise ValueError('not a trial shape')
        base=self.base
        @wrap_attention
        def candidate(layout,q,key,v,fa3):
            if fa3 is not self.module._fa3_varlen or fa3 is None:
                raise RuntimeError('expected DiT FA3')
            sizes=layout.lengths
            if not (len(sizes)==b and min(sizes)>=VISUAL[k] and max(sizes)<=TOKEN_LIMITS[k] and
                    layout.offsets.shape==(b+1,) and q.is_cuda and q.dtype==key.dtype==v.dtype==torch.bfloat16
                    and q.shape==key.shape==v.shape==(sum(sizes),30,128)):
                raise RuntimeError('invalid packed layout')
            self.calls+=1
            self.lo=min(self.lo,min(sizes))
            self.hi=max(self.hi,max(sizes))
            return attention(q,key,v,sizes,layout.offsets,fa3,self.module._fa3_func,self.kind)
        def dispatch(layout,q,key,v,fa3):
            # TextRefiner and other layouts keep their existing call.
            if layout.bound!=BOUND:return base(layout,q,key,v,fa3)
            return candidate(layout,q,key,v,fa3)
        self.cls.attention=dispatch

def parity(device,sizes,varlen,dense,kind,heads=30,dim=128,op=None):
    """Exercise both normal and SAC calls on the same non-contiguous V stride."""
    n=sum(sizes)
    gen=torch.Generator(device=device).manual_seed(4185)
    def rand(*shape):
        return torch.randn(*shape,device=device,dtype=torch.bfloat16,generator=gen)
    cu=torch.tensor([0,*sizes],device=device,dtype=torch.int32).cumsum(0,dtype=torch.int32)
    src=rand(n,3,heads,dim).requires_grad_()
    dy=rand(n,heads,dim)
    cache=ProjectionCache(op=op,rows=n)
    call=wrap_attention(attention)
    def run(which,saved):
        def block(x):
            q,k,v=x.unbind(1)
            y=call(q.contiguous(),k.contiguous(),v,sizes,cu,varlen,dense,which,deterministic=True)
            return y,torch.nn.functional.silu(y)
        kw={'context_fn':cache.contexts} if saved else {}
        out,sw=checkpoint(block,src,use_reentrant=False,**kw)
        dx,=torch.autograd.grad(sw,src,dy)
        return out.detach(),dx
    # Check the default forward dispatch too, without changing training flags.
    with torch.no_grad():
        q,k,v=src.unbind(1)
        q,k=q.contiguous(),k.contiguous()
        x=attention(q,k,v,sizes,cu,varlen,dense,'off')
        y=attention(q,k,v,sizes,cu,varlen,dense,kind)
        if not torch.isfinite(y).all() or not torch.equal(x,y):return 1
        del q,k,v,x,y
    base=run('off',False)
    for saved in (False,True):
        trial=run(kind,saved)
        for i,(a,z) in enumerate(zip(base,trial)):
            if not torch.isfinite(z).all() or not torch.equal(a,z):return 1+i
        del trial
    return 0 if (cache.saved,cache.reused)==(1,1) else 3

def gpu_routes(device,module,refs,rank):
    import torch.distributed as dist
    allowed=[]
    for k in range(4):
        b=refs[str(k)][0]
        kind=route_name(k,b)
        if kind=='off':allowed.append(False);continue
        # Split edge cases and interior lengths over the already assigned ranks.
        ns=(0,1,31,63,64,127,128,129,239,255,256,511,512,1023,2047,2048)
        sizes=tuple(VISUAL[k]+ns[(rank+j*7)%16] for j in range(b))
        err=parity(device,sizes,module._fa3_varlen,module._fa3_func,kind)
        code=torch.tensor([err],device=device,dtype=torch.int32)
        dist.all_reduce(code,op=dist.ReduceOp.MAX)
        status=int(code.item())
        allowed.append(status==0)
        print('FA3_SHAPE_CHECK',rank,k,kind,sizes,err,status,flush=True)
    return allowed
