from io_steps24 import StepIO,validate_io
from copy import deepcopy
from statistics import median
import json
def reject(f):
    try:f()
    except (AssertionError,RuntimeError,ValueError):return
    raise AssertionError('unexpected pass')
for n in (24,48):
    z=StepIO(n)
    reject(z.report)
    reject(lambda:z.mark(1))
    for i in range(n+1):z.mark(i)
    reject(lambda:z.mark(n+1))
    x=json.loads(json.dumps(z.report()))
    state=validate_io(x,n)
    assert state in ('full','rusage_only')
    print('CPU',n,state,'median_probe_us',round(median(x['probe_ns'])/1000,2))
    for key in x['total']['counts']:
        y=deepcopy(x)
        y['steps'][0]['counts'][key]+=1
        reject(lambda:validate_io(y,n))
    for drop in range(n+1):
        a=StepIO(n,iter([(None if i==drop else (i,)*4,i,i,i,i,1) for i in range(n+1)]).__next__)
        for i in range(n+1):a.mark(i)
        assert validate_io(a.report(),n)=='rusage_only'
    a=StepIO(n,iter([((i,)*4,n-i,i,i,i,1) for i in range(n+1)]).__next__)
    for i in range(n+1):a.mark(i)
    assert validate_io(a.report(),n)=='invalid'
print('CPU PASS step order, count conservation, counter reset and 74 unavailable snapshots')
