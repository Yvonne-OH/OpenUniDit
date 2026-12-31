"""Window-local CPU timing, no CUDA calls or GC policy changes."""
import gc,time,resource,threading

class HostWindow:
    def __init__(self,steps,gas):
        if steps not in (24,48) or gas not in (2,4):raise ValueError('unexpected dimensions')
        self.gas=gas
        self.rows=[[0]*7 for _ in range(steps*gas*3)]
        self.gc_rows=[[0]*5 for _ in range(256)]
        self.count=self.ngc=self.gen2=0
        self.n=[0,0,0]
        self.durations=[0,0,0]
        self.label=self.pending=-1
        self.active=self.closed=False
        self.callback=self.on_gc
    def __enter__(self):
        if self.active or self.closed:raise RuntimeError('reuse')
        self.main=threading.get_ident()
        self.active=True
        self.zero=time.perf_counter_ns()
        gc.callbacks.append(self.callback)
        return self
    def on_gc(self,phase,info):
        if not self.active:return
        t=time.perf_counter_ns()
        if phase=='start':
            self.pending=t
            self.gc_index=self.label
            self.same=int(threading.get_ident()==self.main)
        elif self.pending>=0:
            g=info['generation']
            dt=t-self.pending
            self.n[g]+=1
            self.durations[g]+=dt
            if dt>=1000000 or g==2:
                if self.ngc<len(self.gc_rows):
                    r=self.gc_rows[self.ngc]
                    r[0]=self.gc_index
                    r[1]=g
                    r[2]=self.pending-self.zero
                    r[3]=dt
                    r[4]=self.same
                self.ngc+=1
            self.pending=-1
    def begin(self,step,micro,phase):
        i=((step-1)*self.gas+micro)*3+phase
        if not self.active or self.label!=-1 or i!=self.count or i>=len(self.rows):raise RuntimeError('unordered spans')
        self.label=i
        self.ru=resource.getrusage(resource.RUSAGE_THREAD)
        self.cpu=time.thread_time_ns()
        self.t=time.perf_counter_ns()
    def end(self):
        now=time.perf_counter_ns()
        if not self.active or self.label<0:raise RuntimeError('missing span')
        cpu=time.thread_time_ns()
        ru=resource.getrusage(resource.RUSAGE_THREAD)
        r=self.rows[self.label]
        r[0]=self.t-self.zero
        r[1]=now-self.t
        r[2]=cpu-self.cpu
        r[3]=ru.ru_nvcsw-self.ru.ru_nvcsw
        r[4]=ru.ru_nivcsw-self.ru.ru_nivcsw
        r[5]=ru.ru_majflt-self.ru.ru_majflt
        r[6]=ru.ru_minflt-self.ru.ru_minflt
        self.label=-1
        self.count+=1
    def close(self):
        if self.active:
            self.active=False
            gc.callbacks.remove(self.callback)
            self.closed=True
    def __exit__(self,*_):
        self.close()
    def report(self):
        if not self.closed or self.count!=len(self.rows) or self.label!=-1:raise RuntimeError('incomplete capture')
        return dict(spans=self.rows,gc=self.gc_rows[:self.ngc],gc_total=self.n,gc_ns=self.durations,
                    lost=max(0,self.ngc-len(self.gc_rows)),pending=self.pending!=-1)
