"""Diagnostic only. No bindings changed on import. Use inside a future isolated training job."""
from math import isfinite
from statistics import median

# Separate timestamps from previous mode3 evidence. Never pool ranks or layouts.
SHAPES=((7482,0),(8474,1),(8333,1),(16557,0))
EDGES=(0,1,31,63,64,127,128,129,239,255,256,511,512,1023,2047,2048)

def timed(row):
    if type(row)!=dict or row.get('exact') is not True:return False
    if row.get('forward')!=[[0,0.]]*4 or row.get('diff')!=[[0,0.]]*5:return False
    a=row.get('ms')
    return type(a)==list and len(a)==4 and all(type(x) in (int,float) and isfinite(x) and x>0 for x in a)

def before_fa(rows):
    """Gate on 16 complete probes, both layouts, with all four shapes bit exact."""
    if set(rows)!=set(range(16)):return set()
    keys={f'{n}_{l}' for n,_ in SHAPES for l in (0,1)}
    for r,p in rows.items():
        if type(p)!=dict or p.get('rank')!=r:return set()
        probes=p.get('vector')
        if type(probes)!=dict or set(probes)!=keys or not all(timed(t) for t in probes.values()):return set()
    result=set()
    for k,(n,l) in enumerate(SHAPES):
        arms=[p['vector'][f'{n}_{l}']['ms'] for p in rows.values()]
        if sum(b<a and c<d for a,b,c,d in arms)>=12 and median(b/a for a,b,c,d in arms)<1 and median(c/d for a,b,c,d in arms)<1:
            result.add(k)
    return result

def approved(rows,previous):
    """Existing mode3 must also have passed all applicable previous checks."""
    cand=before_fa(rows)
    if not cand:return set()
    for p in rows.values():
        for name in ('local','worst'):
            codes=p.get(name)
            if type(codes)!=list or len(codes)!=4 or any(type(x)!=int or not 0<=x<=11 for x in codes):return set()
    worst=[max(x['local'][j] for x in rows.values()) for j in range(4)]
    if any(p['worst']!=worst for p in rows.values()):return set()
    return {k for k in cand if k in previous and worst[k]==0}

def gate(device,module,rank):
    """Do not catch OOM or runtime failures. A parity failure on any rank vetoes the candidate."""
    import torch
    import torch.distributed as dist
    from gate16 import check,VISUAL
    from vec19 import Pair19,probe19
    assert torch.device(device).type=='cuda' and dist.get_world_size()==16 and dist.get_rank()==rank
    assert module._FA3
    state=torch.cuda.get_rng_state(device)
    try:
        vectors=probe19(device,rank)
    except ValueError as e:
        if str(e) not in ('pair forward or rstd mismatch','pair gradient mismatch'):raise
        vectors={}
    ok=torch.tensor([int(bool(vectors))],dtype=torch.int32,device=device)
    dist.all_reduce(ok,op=dist.ReduceOp.MIN)
    codes=[11]*4
    if ok.item():
        for k,bs in enumerate((2,2,1,1)):
            sizes=tuple(VISUAL[k]+EDGES[(rank+7*j)%16] for j in range(bs))
            codes[k]=check(device,module,sizes,'single' if k==3 else 'off',k in (1,2),3,Pair19.apply)
    assert torch.equal(state,torch.cuda.get_rng_state(device))
    t=torch.tensor(codes,device=device,dtype=torch.int32)
    dist.all_reduce(t,op=dist.ReduceOp.MAX)
    return dict(rank=rank,vector=vectors,local=codes,worst=t.tolist())
