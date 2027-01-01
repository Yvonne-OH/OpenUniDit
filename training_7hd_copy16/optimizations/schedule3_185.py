"""Third round: add FFN retention only after measuring the matching attention window."""
from .projection185 import budget
from .window185 import budget as attention_budget
from .schedule185 import ok, trim_count

def parameters(row):
    return tuple(row[k] for k in ('b','ac','pipe','mode','keep','project'))

def schedule(records,refs,order=(2,0,3,1)):
    for k in order:
        base=(1,(0,0,16,27)[k],0,'none',0,0)
        b,n,p,m,a=refs[str(k)]
        assert b in (1,2,4) and 0<=a<=n<=36 and p in (0,1,2) and m in ('none','tail','ff')
        ref=(b,n,p,m,a,0)
        yield ('base',k,*base)
        if base!=ref:yield ('ref',k,*ref)
        if not ok(records[-1]):continue
        anchor=records[-1]
        # The prior winner can have little room or use a concurrent VAE.
        # Evaluate a same-batch H2D control and, when needed, a higher AC count.
        controls=[]
        if p==1:controls.append((b,n,2,m,0,0))
        # The previous replay had a faster 4-block H2D window at 720p.
        # Re-budget from this job's 6-block H2D control before trying it.
        trim720=(k==0 and (b,n,p,m)==(2,6,1,'tail'))
        if trim720:controls.append((2,4,2,'tail',0,0))
        if b==(2,2,1,1)[k] and m=='tail' and n<(9,13,8,27)[k]:
            controls.append((b,(9,13,8,27)[k],2,m,0,0))
        if n==0:controls.append((b,(6,7,10,25)[k],0,'tail',0,0))
        candidates=[]
        for control in [ref]+controls:
            if trim720 and control[1]==4:
                matched=[r for r in records if r['k']==0 and parameters(r)==(2,6,2,'tail',0,0)]
                if len(matched)!=1 or trim_count(matched[0])<2:continue
            if control!=ref:
                if any(parameters(x)==control for x in records if x['k']==k):continue
                yield ('control',k,*control)
                current=records[-1]
            else:current=anchor
            if not ok(current) or current['pipe']==1:continue
            if current['keep']==0:
                keep=attention_budget(current)
                if not keep:continue
                yield ('attn',k,*control[:4],keep,0)
                current=records[-1]
                if not ok(current):continue
            count=budget(current)
            if not count:continue
            yield ('project',k,*parameters(current)[:5],count)
            if ok(records[-1]):candidates.append(records[-1])
        if not candidates: continue
        best=min(candidates,key=lambda x:x['sec'])
        for tag in ('A1','B1','B2','A2'):
            yield (tag,k,*parameters(anchor if tag[0]=='A' else best))
