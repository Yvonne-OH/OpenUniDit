"""Audit the timed major collections separately from model checks."""
def check_gc(x):
    g=x['gc13']
    n=len(x['steps'])
    width=x['width']
    assert n in (24,48) and width in (1920,2048) and g['width']==width
    assert x['height']==(1088 if width==1920 else 2048)
    assert g['trial'] is (x['tag'] in ('Fprobe','FB1','FB2'))
    assert len(g['threshold'])==3 and all(type(v)==int and v>0 for v in g['threshold'])
    assert g['limit_kib']==524288 and g['initial_kib']>0
    rss=g['rss_kib']
    assert len(rss)==n and all(type(v)==int and v>0 for v in rss)
    if not g['trial']:
        assert not g['positions'] and not g['major'] and g['fallback'] is False
        return
    expected=[18,43] if width==1920 else list(range(8,n+1,10))
    expected=[i for i in expected if i<=n]
    assert g['positions']==expected
    over=next((j for j,r in enumerate(rss,1) if r>g['initial_kib']+524288),None)
    assert g['fallback'] is (over is not None)
    if over is not None:expected=[j for j in expected if j<over]+[over]
    assert [a[0] for a in g['major']]==expected
    h=x['host11']
    events=[e for e in h['gc'] if e[1]==2]
    assert not h['lost'] and not h['pending']
    assert len(events)==h['gc_total'][2]>=len(expected)
    if over is None:assert len(events)==len(expected)
    for (j,t,objects),(slot,gen,start,duration,main) in zip(g['major'],events):
        assert slot==-1 and main==1 and 0<duration<=t and objects>=0
        # HostWindow starts just before clock_start and begin. timer includes collection.
        assert sum(x['steps'][:j-1])*1e9<=start
        assert start+duration<=sum(x['steps'][:j])*1e9+10000000
