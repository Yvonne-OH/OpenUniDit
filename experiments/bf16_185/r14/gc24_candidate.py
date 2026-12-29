"""Local to one training worker, timed windows only. Leave young generations automatic."""
import gc,sys,time
from pathlib import Path

def anon_kib():
    with Path('/proc/self/status').open() as f:
        for line in f:
            if line.startswith('RssAnon:'):
                n=int(line.split()[1])
                if n>0:return n
    raise RuntimeError('missing RssAnon')

def supported():
    return (sys.implementation.name=='cpython' and (3,11)<=sys.version_info[:2]<(3,14)
            and gc.isenabled() and min(gc.get_threshold())>0)

class AlignedMajor:
    """Arm after warmup. Call after the existing metric reduction but before recording wall time."""
    def __init__(self,trial,n,*,width,read=anon_kib,limit_kib=512*1024):
        if type(trial) is not bool or n not in (24,48) or type(limit_kib)!=int or limit_kib<=0:
            raise ValueError('invalid window')
        if type(width)!=int or width not in (1920,2048):raise ValueError("no measured cadence")
        self.width=width
        self.positions=tuple(i for i in ((18,43) if width==1920 else (8,18,28,38,48)) if i<=n)
        if trial and not self.positions:raise ValueError("no full GC scheduled in window")
        self.trial,self.n,self.limit,self.read=trial,n,limit_kib,read
        self.active=self.closed=self.fallback=False
        self.step=0
        self.times=[]
        self.rss=[]
    def __enter__(self):
        if self.active or self.closed or not supported():raise RuntimeError('requires active CPython 3.11-3.13 generational GC')
        self.old=gc.get_threshold()
        self.initial=self.read()
        self.tuned=self.old[:2]+(1000000000,) if self.trial else self.old
        if self.trial:gc.set_threshold(*self.tuned)
        self.active=True
        return self
    def advance(self,step):
        if not self.active or step!=self.step+1 or step>self.n:raise RuntimeError('invalid GC boundary')
        if not gc.isenabled() or gc.get_threshold()!=(self.old if self.fallback else self.tuned):
            raise RuntimeError('unexpected GC state')
        self.step=step
        current=self.read()
        self.rss.append(current)
        if self.trial and not self.fallback:
            over=current-self.initial>self.limit
            if over or step in self.positions:
                start=time.perf_counter_ns()
                objects=gc.collect(2)
                self.times.append((step,time.perf_counter_ns()-start,objects))
                if over:
                    gc.set_threshold(*self.old)
                    self.fallback=True
    def close(self):
        if self.active:
            if self.trial:gc.set_threshold(*self.old)
            self.active=False
            self.closed=True
    def __exit__(self,*args):
        self.close()
    def report(self):
        if not self.closed or self.step!=self.n or not gc.isenabled() or gc.get_threshold()!=self.old:
            raise RuntimeError('incomplete GC trial')
        if self.trial and not self.fallback and tuple(x[0] for x in self.times)!=self.positions:
            raise RuntimeError("incomplete major collection")
        return dict(width=self.width,positions=list(self.positions) if self.trial else [],trial=self.trial,fallback=self.fallback,major=self.times,initial_kib=self.initial,
                    rss_kib=self.rss,limit_kib=self.limit,threshold=self.old)
