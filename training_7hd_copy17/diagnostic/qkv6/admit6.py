"""Peak allowance for transient materialization of Q, K and V before releasing packed storage."""
from math import isfinite
from schedule5_185 import ok
LIMITS=(5648,6144,10208,18432)

def extra(k,bs):
    if type(k)!=int or not 0<=k<4 or type(bs)!=int or bs!=(2,2,1,1)[k]:
        raise ValueError('unexpected shape')
    return LIMITS[k]*bs*3*3840*2*1.35/2**30

def admit_layout(k,bs,overlap,controls):
    if not controls:return False
    margin=extra(k,bs)
    for r in controls:
        if (r['k']!=k or r['b']!=bs or r['overlap']!=overlap or not ok(r)
                or not (isfinite(r['peak']) and isfinite(r['free']))
                or r['peak']<=0 or r['peak']+margin>71 or r['free']-margin<5):
            return False
    return True
