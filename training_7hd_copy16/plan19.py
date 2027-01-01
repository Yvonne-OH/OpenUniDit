from budget10_185 import estimate
from schedule10_185 import gate
from switch10 import choose,safe
from diagnostic.qkv6.admit6 import admit_layout
from plan16 import LONG,aligned,norm_ok

# Frozen before preflight based on the completed predecessor.
PROJ2048=3
CONTROL2048='mode3'
def variant(tag,k):
    if tag in ('Fprobe','FB1','FB2'):return 'vector'
    if tag in ('Fctrl','FA1','FA2'):return 'mode3' if k==2 else CONTROL2048
    return 'original'
def fused(tag,k):return variant(tag,k)!='original'

def schedule(records,refs,routes,*,qk_ok,local=False,layout=(False,)*4):
    estimate(refs)
    for k in (2,3):
        cfg=tuple(refs[str(k)][:8])
        if k==3:cfg=(*cfg[:5],PROJ2048,*cfg[6:])
        planar=k==2
        yield ('base',k,1,(16,27)[k-2],0,'none',0,0,False,False,False,False)
        if k not in qk_ok or not safe(records[-1]) or cfg[6] and not routes[k]:continue
        if planar:
            if not layout[k]:continue
            yield ('layout_ref',k,*cfg,False,False)
            if not safe(records[-1]) or not admit_layout(k,1,False,[records[-1]]):continue
        yield ('ref',k,*cfg,False,planar)
        off=records[-1]
        if not gate(off) or k==3 and off['free']<7:continue
        yield ('overlap',k,*cfg,True,planar)
        on=records[-1]
        if not safe(on) or on['free']<5.25:continue
        if k==2 and choose(k,off,on,7,0)>=7:
            alt=(*cfg[:5],7,*cfg[6:])
            yield ('Dref',k,*alt,False,planar)
            trial=records[-1]
            if not safe(trial):continue
            if gate(trial) and trial['free']>=max(6.75,5.25+max(0,off['free']-on['free'])):
                yield ('Dprobe',k,*alt,True,planar)
                if not safe(records[-1]):continue
                if records[-1]['free']>=5.25:cfg=alt
        if k==2 and cfg[5]!=7:continue
        if fused('Fctrl',k):
            yield ('Fctrl',k,*cfg,True,planar)
            if not safe(records[-1]) or records[-1]['free']<5.25:continue
        yield ('Fprobe',k,*cfg,True,planar)
        if not safe(records[-1]) or records[-1]['free']<5.25:continue
        for tag in LONG:
            yield (tag,k,*cfg,True,planar)
            if not safe(records[-1]):break
