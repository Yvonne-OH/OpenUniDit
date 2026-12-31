"""Exercise proposed measurement order with the same GC/host probes used by the trial."""
from contextlib import ExitStack
from host_window11 import HostWindow
from gc24_candidate import AlignedMajor
from proof_gc24 import check_gc
from io_steps24 import StepIO,validate_io
import time,json,gc
initial=gc.get_threshold(),list(gc.callbacks)
for width in (1920,2048):
    for n in (24,48):
        for arm in (False,True):
            with ExitStack() as stack:
                stats=StepIO(n)
                h=HostWindow(n,4)
                major=stack.enter_context(AlignedMajor(arm,n,width=width))
                stats.mark(0)
                stack.enter_context(h)
                begin=prev=time.perf_counter()
                steps=[]
                for j in range(1,n+1):
                    for m in range(4):
                        for p in range(3):
                            h.begin(j,m,p)
                            h.end()
                    major.advance(j)
                    stats.mark(j)
                    now=time.perf_counter()
                    steps.append(now-prev)
                    prev=now
                h.close()
                major.close()
                report=dict(width=width,height=1088 if width==1920 else 2048,
                            tag=('Fprobe' if arm else 'Fctrl') if n==24 else ('FB2' if arm else 'FA2'),
                            steps=steps,host11=h.report(),gc13=major.report(),io24=stats.report())
            x=json.loads(json.dumps(report))
            check_gc(x)
            assert validate_io(x['io24'],n) in ('full','rusage_only')
            assert not x['gc13']['fallback']
            assert all(0<t*1e9 and dt<t*1e9 for t,dt in zip(steps,x['io24']['probe_ns'][1:],strict=True))
            assert initial==(gc.get_threshold(),list(gc.callbacks))
print('CPU PASS 8 GC/host/IO windows including timed final collection and restoration')
