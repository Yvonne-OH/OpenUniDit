"""Report intersections of GC with CPU submissions; no assumption about CUDA synchronization."""
from statistics import median
from math import isfinite
def require(ok):
    if not ok:raise ValueError("invalid host timing")
def validate(x):
    h=x['host11']
    n=len(x['steps'])
    gas=x['gas']
    spans=h['spans']
    require(gas in (2,4) and n in (24,48) and len(spans)==n*gas*3)
    require(not h['pending'] and h['lost']==0)
    for k in ('gc_total','gc_ns'):
        require(len(h[k])==3 and all(type(v)==int and v>=0 for v in h[k]))
    end=0
    for row in spans:
        require(len(row)==7 and all(type(v)==int and v>=0 for v in row))
        t,wall=row[:2]
        require(t>=end and wall>0)
        end=t+wall
    require(end<=sum(x['steps'])*1e9+10000000)
    last=0
    count=[0]*3
    ns=[0]*3
    for slot,g,t,dt,main in h['gc']:
        require(all(type(v)==int for v in (slot,g,t,dt,main)))
        require(-1<=slot<len(spans) and g in (0,1,2) and main in (0,1))
        require(t>=last and dt>=0 and (g==2 or dt>=1000000))
        last=t+dt
        count[g]+=1
        ns[g]+=dt
    require(count[2]==h['gc_total'][2] and ns[2]==h['gc_ns'][2])
    require(all(count[g]<=h['gc_total'][g] and ns[g]<=h['gc_ns'][g] for g in range(3)))
    for p in ('fwd','bwd','opt'):
        v=x['phase_micro_ms'][p]
        require(len(v)==n*gas and all(isfinite(a) and a>=0 for a in v))
def describe(x,j,m,phase):
    gas=x['gas']
    h=x['host11']
    idx=('fwd','bwd','opt').index(phase)
    i=(j*gas+m)*3+idx
    t,w,c,vol,invol,maj,minor=h['spans'][i]
    gc=[max(0,min(t+w,a+d)-max(t,a)) for _,_,a,d,_ in h['gc']]
    def ms(v):return round(v/1e6,3)
    similar=h['spans'][m*3+idx::gas*3]
    return dict(rank=x['rank'],node=x['clock_node'],gpu=x['smi_index'],step=j+1,micro=m+1,phase=phase,
         event_ms=round(x['phase_micro_ms'][phase][j*gas+m],3),host_ms=ms(w),thread_ms=ms(c),
         host_excess_ms=ms(w-median(r[1] for r in similar)),gc_overlap_ms=ms(sum(gc)),
         voluntary=vol,involuntary=invol,major=maj,minor=minor)
def tails(group):
    require(set(group)==set(range(16)))
    n=len(group[0]['steps'])
    gas=group[0]['gas']
    for rank,x in group.items():
        require(rank==x['rank'] and len(x['steps'])==n and x['gas']==gas and x['seq']==group[0]['seq'])
        validate(x)
    worst=[max(x['steps'][j] for x in group.values()) for j in range(n)]
    ref={(r,m):median(x['phase_micro_ms']['fwd'][m::gas]) for r,x in group.items() for m in range(gas)}
    for j in sorted(range(n),key=worst.__getitem__,reverse=True)[:3]:
        delta,r,m=max((x['phase_micro_ms']['fwd'][j*gas+m]-ref[r,m],r,m)
                      for r,x in group.items() for m in range(gas))
        out=describe(group[r],j,m,'fwd')
        out.update(fwd_excess_ms=round(delta,3),step_excess_ms=round((worst[j]-median(worst))*1000,3))
        yield out
