import gc,time,copy,json
from host_window11 import HostWindow
from gc24_candidate import AlignedMajor,supported
from proof_gc24 import check_gc
assert supported()
def state():return gc.isenabled(),gc.get_threshold(),tuple(gc.callbacks)
old=state()
def case(w,n,trial,over=0):
    rss=[1000]*(n+1)
    rss[1:]=[1000+524288]*n
    if over:rss[over]+=1
    times=[]
    with AlignedMajor(trial,n,width=w,read=iter(rss).__next__) as a,HostWindow(n,4) as h:
        prev=time.perf_counter()
        for j in range(1,n+1):
            for m in range(4):
                for p in range(3):
                    h.begin(j,m,p)
                    h.end()
            a.advance(j)
            now=time.perf_counter()
            times.append(now-prev)
            prev=now
            assert gc.isenabled() and gc.get_threshold()[:2]==old[1][:2]
            if over and j>=over:assert gc.get_threshold()==old[1]
    assert state()==old
    x=dict(width=w,height=1088 if w==1920 else 2048,steps=times,gc13=a.report(),host11=h.report(),
           tag=('Fprobe' if n==24 else 'FB1') if trial else 'FA1')
    check_gc(json.loads(json.dumps(x)))
    assert a.fallback==bool(over)
    return x
def reject(x):
    try:check_gc(x)
    except AssertionError:return
    raise AssertionError('unexpected pass')
for w in (1920,2048):
    for n in (24,48):
        case(w,n,False)
        x=case(w,n,True)
        for j in range(1,n+1):case(w,n,True,j)
        for field,value in [('positions',[]),('fallback',True),('major',[]),('width',1024),('limit_kib',524289)]:
            reject(dict(x,gc13=dict(x['gc13'],**{field:value})))
        for index,value in [(0,0),(2,0),(3,0),(4,0)]:
            r=copy.deepcopy(x)
            next(e for e in r['host11']['gc'] if e[1]==2)[index]=value
            reject(r)
        reject(dict(x,tag='FA1'))
        try:
            with AlignedMajor(True,n,width=w) as a:a.advance(2)
        except RuntimeError:pass
        else:raise AssertionError
        assert state()==old
for w in (1280,1024):
    try:AlignedMajor(True,48,width=w)
    except ValueError:pass
    else:raise AssertionError
print('CPU PASS 8 schedules, 144 RSS fallbacks, 40 corrupt reports, GC restoration')
