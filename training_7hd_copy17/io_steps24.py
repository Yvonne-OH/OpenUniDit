"""For both arms. Sample process counters before step 1 and after timed GC inside each step.
Only emit counter deltas after the timer stops. Never infer BOS bytes from these counters.
"""
from io_boundary21 import snapshot,delta,KEYS
class StepIO:
    def __init__(self,n,read=snapshot):
        if type(n)!=int or n not in (24,48):raise ValueError('invalid window')
        self.n=n
        self.rows=[None]*(n+1)
        self.read=read
        self.pos=0
    def mark(self,j):
        if j!=self.pos or j>self.n:raise RuntimeError('counter order')
        self.rows[j]=self.read()
        self.pos+=1
    def report(self):
        if self.pos!=self.n+1:raise RuntimeError('incomplete counters')
        pairs=[delta(a,b) for a,b in zip(self.rows[:-1],self.rows[1:],strict=True)]
        total=delta(self.rows[0],self.rows[-1])
        return dict(total=total,steps=pairs,probe_ns=[r[-1] for r in self.rows])
def validate_io(x,n):
    assert n in (24,48) and set(x)=={'total','steps','probe_ns'}
    total,steps,ns=x['total'],x['steps'],x['probe_ns']
    assert len(steps)==n and len(ns)==n+1 and all(type(t)==int and t>0 for t in ns)
    for i,d in enumerate([*steps,total]):
        assert set(d)=={'valid','io_available','counts','probe_ns'}
        assert type(d['io_available']) is type(d['valid']) is bool
        assert d['probe_ns']==(ns[i]+ns[i+1] if i<n else ns[0]+ns[-1])
        keys={'majflt','minflt','inblock','oublock'}
        if d['io_available']:keys.update(KEYS)
        assert set(d['counts'])==(keys if d['valid'] else set())
        assert all(type(v)==int and v>=0 for v in d['counts'].values())
    if not all(d['valid'] for d in [*steps,total]):return 'invalid'
    full=all(d['io_available'] for d in steps)
    if full:assert total['io_available']
    for k,v in total['counts'].items():
        if full or k not in KEYS:assert v==sum(d['counts'][k] for d in steps)
    return 'full' if full else 'rusage_only'
