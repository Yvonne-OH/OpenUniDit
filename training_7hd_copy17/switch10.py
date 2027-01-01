"""Switch only at a complete update boundary, before the next replay."""
from math import isfinite
from optimizations.projection185 import ProjectionCache,bind as bind_up
from optimizations.window185 import TOKEN_LIMITS
from down185 import DownCache,bind as bind_down

def switch(model):
    up,down=bind_up(model),bind_down(model)
    def select(direction,n,rows,*,width=3840,op=None):
        if direction not in ('up','down') or type(n)!=int or not 0<=n<=len(model._retain_attention_ids):
            raise ValueError('bad projection selection')
        if type(rows)!=int or rows<=0:raise ValueError('bad bound')
        prev=model._attention_cache
        if prev is not None and (prev.saved or prev.reused or isinstance(prev,(DownCache,ProjectionCache))):
            raise RuntimeError('begin a fresh attention window first')
        if model._retain_attention_ids and prev is None:raise RuntimeError('missing attention cache')
        a=up(n if direction=='up' else 0)
        b=down(n if direction=='down' else 0)
        if n:
            cls=DownCache if direction=='down' else ProjectionCache
            model._attention_cache=cls(op,rows=rows,width=width)
        return a or b
    return select

def safe(r):
    return (isfinite(r['free']) and isfinite(r['peak']) and r['free']>=5 and 0<r['peak']<=71
            and not any(r[key] for key in ('fallback','retry','mismatch')))

def choose(k,off,on,keep,up):
    # No credit for displaced expansion. Use a high estimate of all retained rows.
    if type(k)!=int or not 0<=k<4 or type(keep)!=int or type(up)!=int or not 0<=up<=keep<=36:
        raise ValueError('bad control')
    bs=(2,2,1,1)[k]
    for r,mode in ((off,False),(on,True)):
        if (r['k'],r['b'],r['keep'],r['project'],r['overlap'])!=(k,bs,keep,up,mode):
            raise ValueError('unmatched projection control')
        if not safe(r):return 0
    if not off['room']:return 0
    available=min(off['free']-6.25,69.5-off['peak'],on['free']-5.25,70-on['peak'])
    cost=bs*TOKEN_LIMITS[k]*3840*2*1.35/2**30
    n=min(keep,int(available/cost))
    return n if n>=max(2,up+1) else 0
