import math
from proof_gc24 import check_gc
from io_steps24 import validate_io
def verify24(x):
    g=x['gc13']
    check_gc(x)
    status=validate_io(x['io24'],len(x['steps']))
    assert status in ('full','rusage_only','invalid')
    assert all(0 < t <= dt*1e9 for t,dt in zip(x['io24']['probe_ns'][1:],x['steps'],strict=True))
    assert all(math.isfinite(dt) and dt>0 for dt in x['steps'])
    assert len(g['rss_kib'])==len(x['steps']) and g['initial_kib']>0
    assert not x['shadow13'] and x['tag'] not in ('GB1','GB2','Gprobe')
    p=x['norm15']
    if x['seq']!=0:
        assert p is None
        return
    if 'unavailable' in p:
        assert set(p)=={'unavailable'} and p['unavailable']
        return
    f=p['forward']
    ns=(7482,8474,8333,16557)
    assert set(f)=={f'{n}_{m}' for n in ns for m in range(4)}
    def valid(ds,count):
        assert len(ds)==count and all(type(i)==int and i>=0 and math.isfinite(e) and e>=0 and (i>0 or e==0) for i,e in ds)
    for ds in f.values():valid(ds,4)
    eligible=[m for m in (1,2,3) if all(v==[0,0.] for n in ns for v in f[f'{n}_{m}'])]
    assert set(p['grad'])=={f'{n}_{m}_{l}' for n in ns for m in eligible for l in ('strided','planar')}
    for row in p['grad'].values():
        valid(row['diff'],5)
        assert row['exact'] is all(v==[0,0.] for v in row['diff'])
        assert len(row['ms'])==4 and all(math.isfinite(t) and t>0 for t in row['ms'])
