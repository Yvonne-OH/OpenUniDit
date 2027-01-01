"""A is the validated overlap route. B only switches FFN projection retention."""
from budget10_185 import estimate
from diagnostic.qkv6.admit6 import admit_layout
from switch10 import choose,safe
LONG=('DA1','DB1','DB2','DA2')
def down(tag):
    return tag in ('Dref','Dprobe','DB1','DB2')
def gate(r):
    return safe(r) and r['room'] and r['free']>=6.75 and r['peak']<=69
def schedule(records,refs,routes,*,local=False,layout=(False,)*4):
    estimate(refs)
    for k in range(4):
        r=refs[str(k)]
        cfg=tuple(r[:8])
        planar=r[9]
        bs,ac,p,mode,keep,up,shape,early=cfg
        yield ('base',k,1,(0,0,16,27)[k],0,'none',0,0,False,False,False,False)
        if not safe(records[-1]) or (shape and not routes[k]):continue
        if planar:
            if not layout[k]:continue
            yield ('layout_ref',k,*cfg,False,False)
            if not safe(records[-1]) or not admit_layout(k,bs,False,[records[-1]]):continue
        yield ('ref',k,*cfg,False,planar)
        off=records[-1]
        if not gate(off) or (k==3 and off['free']<7):continue
        yield ('overlap',k,*cfg,True,planar)
        on=records[-1]
        n=choose(k,off,on,keep,up)
        if not n:continue
        alt=(*cfg[:5],n,*cfg[6:])
        yield ('Dref',k,*alt,False,planar)
        trial=records[-1]
        if not gate(trial) or trial['free']<max(6.75,5.25+max(0,off['free']-on['free'])):continue
        yield ('Dprobe',k,*alt,True,planar)
        if not safe(records[-1]) or records[-1]['free']<5.25:continue
        for tag in LONG:
            yield (tag,k,*(alt if down(tag) else cfg),True,planar)
            if not safe(records[-1]):break
