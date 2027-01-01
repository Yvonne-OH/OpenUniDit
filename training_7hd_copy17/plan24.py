"""High-resolution GC comparison. No submission path. Freeze selected arms only after R13 complete."""
from math import isfinite
from plan19 import schedule as prior_schedule, LONG, norm_ok, safe
from gate19 import approved as vector_approved

def choose_arms(scores):
    # Use R12 validated controls when R13 does not establish a dual win.
    best={2:'mode3',3:'mode3'}
    seen=set()
    for s in scores:
        k={(1920,1088):2,(2048,2048):3}[tuple(s['size'])]
        assert k not in seen and s['trial']=='qk_vector19' and s['control']=='mode3'
        seen.add(k)
        assert s['planar'] is (k==2) and s['overlap'] is True
        assert s['layers']==[7 if k==2 else 3]*2 and s['shape_ab']==[k==3]*2
        assert all(isfinite(s[key]) and s[key]>=5 for key in ('min_free','control_free'))
        d=s['deltas']
        assert len(d)==3 and all(isfinite(x) for x in d)
        assert s['won'] is (d[0]>0 and d[1]>0)
        assert all(isfinite(s[key]) and s[key]>0 for key in ('ips','ref'))
        assert abs(s['ips']/s['ref']-1-d[2])<1e-9
        if s['won'] and d[2]>0 and s['min_free']>=5.25:best[k]='vector'
    return best

def eligible(arms,mode3,evidence):
    assert set(arms)=={2,3} and set(arms.values())<={'mode3','vector'}
    v=vector_approved(evidence,mode3)
    return {k for k in arms if k in mode3 and (arms[k]=='mode3' or k in v)}

def aligned(tag):
    return tag in ('Fprobe','FB1','FB2')

def selected_variant(tag,k,arms):
    return arms[k] if tag in (*LONG,'Fctrl','Fprobe') else 'original'

def schedule(records,refs,routes,*,qk_ok,local=False,layout=(False,)*4):
    # Reuse all prior memory, layout and communication admission rules.
    excluded=set()
    for item in prior_schedule(records,refs,routes,qk_ok=qk_ok,local=local,layout=layout):
        tag,k=item[:2]
        if k in excluded:continue
        if tag in (*LONG,'Fctrl','Fprobe'):
            assert item[7]==(7 if k==2 else 3) and item[-2:]==(True,k==2)
        index=len(records)
        yield item
        assert len(records)==index+1 and records[-1]['k']==k and records[-1]['tag']==tag
        if records[-1]['gc_over']:
            assert aligned(tag)
            excluded.add(k)

ARMS={2: 'mode3', 3: 'vector'}
def variant(tag,k):return selected_variant(tag,k,ARMS)
def fused(tag,k):return variant(tag,k)!='original'
