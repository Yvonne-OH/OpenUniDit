from budget10_185 import controls
from schedule10_185 import gate
from switch10 import choose,safe
from diagnostic.qkv6.admit6 import admit_layout
LONG=('FA1','FB1','FB2','FA2')
def fused(tag):return tag in ('Fprobe','FB1','FB2')
def norm_ok(p):
    return all(p.get('forward',{}).get(f'{n}_{m}')==[[0,0.]]*4
               for n in (7482,8474,8333,16557) for m in (0,3)) and all(
               p.get('grad',{}).get(f'{n}_3_{l}',{}).get('diff')==[[0,0.]]*5 and
               p['grad'][f'{n}_3_{l}']['exact'] is True
               for n in (7482,8474,8333,16557) for l in ('strided','planar'))
def aligned(tag):return False
def select(scores):
    out=controls(3)
    out['1'][5]=4
    out['0'][5]=6
    assert len(scores)<=1 and all(r['trial']=='priority_with_down' and r['size']==[1024,1024] for r in scores)
    return out
def schedule(records,refs,routes,*,qk_ok,local=False,layout=(False,)*4):
    orig=controls(3)
    for k in (0,1):
        n=refs[str(k)][5]
        assert type(n)==int and n==(6,4)[k]
        orig[str(k)][5]=n
    assert orig==refs
    for k in (0,1):
        cfg=tuple(controls(3)[str(k)][:8])
        planar=bool(k)
        yield ('base',k,1,0,0,'none',0,0,False,False,False,False)
        if k not in qk_ok or records[-1].get('gc_over') or not safe(records[-1]):continue
        if planar:
            if not layout[k]:continue
            yield ('layout_ref',k,*cfg,False,False)
            if records[-1].get('gc_over') or not safe(records[-1]) or not admit_layout(k,2,False,[records[-1]]):continue
        yield ('ref',k,*cfg,False,planar)
        off=records[-1]
        if not gate(off):continue
        yield ('overlap',k,*cfg,True,planar)
        on=records[-1]
        if not safe(on) or on['free']<5.25:continue
        n=refs[str(k)][5]
        n=min(n,choose(k,off,on,cfg[4],0))
        if n:
            alt=(*cfg[:5],n,*cfg[6:])
            yield ('Dref',k,*alt,False,planar)
            trial=records[-1]
            if not safe(trial):continue
            if gate(trial) and trial['free']>=max(6.75,5.25+max(0,off['free']-on['free'])):
                yield ('Dprobe',k,*alt,True,planar)
                if records[-1].get('gc_over') or not safe(records[-1]):continue
                if records[-1]['free']>=5.25:cfg=alt
        yield ('Fprobe',k,*cfg,True,planar)
        if records[-1].get('gc_over') or not safe(records[-1]) or records[-1]['free']<5.25:continue
        for tag in LONG:
            yield (tag,k,*cfg,True,planar)
            if records[-1].get('gc_over') or not safe(records[-1]):break
