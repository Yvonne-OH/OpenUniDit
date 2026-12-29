"""Round two: retain attention on measured-safe controls, pair against prior winner."""
from .window185 import budget

def ok(x):
    return x['peak']<=71 and x['free']>=5 and not (x['retry'] or x['fallback'] or x['mismatch'])

def parameters(row):
    return row['b'],row['ac'],row['pipe'],row['mode'],row['keep']

def trim_count(anchor):
    # Same layer-cost guard as round 1, re-evaluated from the new worst rank.
    # Never spend the margin while concurrent VAE workspaces are live.
    k=anchor['k']
    if (not ok(anchor) or anchor['mode']!='tail' or anchor['pipe']==1
            or anchor['b']!=(2,2,1,1)[k]):
        return 0
    spare=min(70-anchor['peak'],anchor['free']-6)
    return max(0,min(2,anchor['ac']-1,int(spare/(1.38,1.55,1.6,3.15)[k])))

def schedule(records,refs,order=(2,0,3,1)):
    # All decisions depend only on values reduced across all ranks.
    for k in order:
        baseline=(1,(0,0,16,27)[k],0,'none',0)
        b,n,p,m=refs[str(k)]
        assert b in (1,2,4) and 0<=n<=36 and p in (0,1,2) and m in ('none','tail','ff')
        prior=(b,n,int(p),m,0)
        yield ('base',k,*baseline)
        base=records[-1]
        if prior!=baseline:
            yield ('ref',k,*prior)
        ref=records[-1]
        if not ok(ref):
            if not ok(base):continue
            ref=base
        # When the overall winner has no checkpointing or no spare memory,
        # include a safe matched control with more checkpointed blocks.
        control=(2,(15,16)[k],0,'none',0) if k<2 else baseline
        if control not in (baseline,prior):
            yield ('control',k,*control)
        # At 2048, 25 whole blocks + 11 FFN tails freed 3.98 GiB vs
        # the same 25 blocks alone. Re-measure before budgeting FA3.
        tail25=(1,25,0,'tail',0)
        if (k==3 and prior[3]!='tail' and ok(base) and base['free']>=8
                and base['peak']<=67 and budget(ref)<25):
            yield ('control',k,*tail25)
        # A matched H2D-only window avoids charging a second VAE workspace
        # against both the cache and the layer trim on 720p.
        if k==0 and prior==(2,6,1,'tail',0) and ok(ref) and parameters(ref)==prior:
            yield ('control',k,2,6,2,'tail',0)
        candidates=[]
        eligible=[x for x in records if x['k']==k and trim_count(x)>0]
        if eligible:
            x=min(eligible,key=lambda row:row['sec'])
            fine=(x['b'],x['ac']-trim_count(x),x['pipe'],'tail',0)
            if not any(row['k']==k and parameters(row)==fine for row in records):
                yield ('fine',k,*fine)
                if ok(records[-1]):candidates.append(records[-1])
        # Re-measure the new layer layout before adding any attention cache.
        controls=[x for x in records if x['k']==k and ok(x) and x['ac'] and x['keep']==0]
        for anchor in controls:
            keep=budget(anchor)
            if not keep:continue
            yield ('retain',k,*parameters(anchor)[:4],keep)
            if ok(records[-1]):candidates.append(records[-1])
        if not candidates:continue
        winner=min(candidates,key=lambda x:x['sec'])
        for tag in ('A1','B1','B2','A2'):
            yield (tag,k,*parameters(ref if tag[0]=='A' else winner))
