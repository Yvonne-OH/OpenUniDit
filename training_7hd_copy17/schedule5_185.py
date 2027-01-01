"""Hold replay and all model settings constant during the ZeRO-2 ABBA."""
def ok(r):
    return (r['peak']<=71 and r['free']>=5 and
            not any(r[key] for key in ('retry','fallback','mismatch')))

def schedule(records,refs,routes,order=(0,1,2,3),*,local=False):
    for k in order:
        ref=tuple(refs[str(k)])
        b,n,p,m,a,z,shape,early=ref
        assert b==(2,2,1,1)[k] and (n,p,a,z)==((6,1,6,0),(8,2,8,0),(5,2,5,0),(24,2,24,3))[k]
        assert type(shape)==type(early)==bool and not (shape and early)
        assert m in ('tail','remat') and (not (shape or early) or m=='tail')
        assert not early or k==0
        if shape and not routes[k]:
            ref=(*ref[:6],False,False)
        base=(1,(0,0,16,27)[k],0,'none',0,0,False,False)
        yield ('base',k,*base,False)
        if records[-1]['mismatch']:raise RuntimeError("baseline audit failed")
        yield ('ref',k,*ref,False)
        r=records[-1]
        if not ok(r):continue
        if local:
            for tag in ('NA1','NB1','NB2','NA2'):
                yield (tag,k,*ref,False)
                if not ok(records[-1]):break
        if not ok(records[-1]) or not r['room']:continue
        yield ('overlap',k,*ref,True)
        if not ok(records[-1]):continue
        for tag in ('A1','B1','B2','A2'):
            yield (tag,k,*ref,tag.startswith('B'))
            if not ok(records[-1]):break
            if tag=='A1' and not records[-1]['room']:break
