"""Bounded asynchronous step recorder. No tensor copies, event waits or process groups."""
import collections, ctypes, gc, json, os, queue, resource, socket, threading, time
from pathlib import Path

def atomic(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,separators=(',',':'),allow_nan=False))
    tmp.replace(p)

def clock():
    # Linux x86_64 struct timex. maxerror is a conservative bound, not an offset correction.
    try:
        if os.uname().machine!='x86_64': return None
        buf=ctypes.create_string_buffer(512)
        code=ctypes.CDLL(None).adjtimex(ctypes.byref(buf))
        if code not in (0,1,2,3,4) or ctypes.c_int.from_buffer(buf,40).value & 64:return None
        us=ctypes.c_long.from_buffer(buf,24).value
        if 0<us<16000000:return us/1000
    except Exception: pass

def ports(last,base=Path('/sys/class/infiniband')):
    out={}
    for i in range(8):
        k='mlx5_%d'%i
        d=base/k/'ports/1'
        out[k+':1']=None
        try:
            if (d/'link_layer').read_text().strip()!='InfiniBand':raise ValueError()
            a,b=(int((d/'counters'/('port_'+n+'_data')).read_text())*4 for n in ('rcv','xmit'))
            now=time.monotonic()
            prev=last.get(k)
            last[k]=now,a,b
            if prev:
                t,x,y=prev
                dt=now-t
                if 0<dt<15 and a>=x and b>=y:
                    out[k+':1']=dict(seconds=dt,rx_bytes=a-x,tx_bytes=b-y,rx_GBs=(a-x)/dt/1e9,tx_GBs=(b-y)/dt/1e9,end_ns=time.time_ns())
        except Exception:last.pop(k,None)
    return out

def cpu():
    r=resource.getrusage(resource.RUSAGE_THREAD)
    try:
        fields=Path('/proc/thread-self/schedstat').read_text().split()
        wait=int(fields[1]) or None
    except Exception:wait=None
    return wait,r.ru_nvcsw,r.ru_nivcsw

def baseline(hist,row,ok):
    b={}
    for k in ('ms','fw_ms','bw_ms','optimizer_ms','ar_stream_ms','sync_ms','schedule_ms','gc_ms','fetch_ms'):
        v=row.get(k)
        h=hist.setdefault((row['profile'],k),collections.deque(maxlen=256))
        a=sorted(h)
        p=a[(len(a)-1)//2] if a else None
        q=a[(95*len(a)-1)//100] if a else None
        b[k]=dict(n=len(a),p50=p,p95=q,delta50=v-p if a and v!=None else None,delta95=v-q if a and v!=None else None)
        if ok and v is not None:h.append(v)
    return b

class Trigger:
    def __init__(self,c):
        self.c=c
        self.n=0
        self.prev=None
        self.last={}
    def update(self,s,ms,skip):
        c=self.c
        if self.prev!=s-1 or skip:self.n=0
        self.prev=s
        if skip:return
        self.n=self.n+1 if ms*c['threshold']>1024000 else 0
        reasons=[]
        if self.n>=c['consecutive']: reasons.append('throughput')
        if ms>c['seconds']*1000:reasons.append('single')
        reasons=[key for key in reasons if s-self.last.get(key,-10**9)>=c['cooldown']]
        if reasons:
            self.last.update({key:s for key in reasons})
            return reasons

class Recorder:
    def __init__(self,c,rank,initial,cuda,root):
        self.c,self.rank,self.initial,self.cuda,self.root=c,rank,initial,cuda,Path(root)
        self.host=socket.gethostname()
        self.buf=collections.deque(maxlen=c['before']+c['after']+32)
        self.q=queue.Queue(8)
        self.hist={}
        self.det=Trigger(c)
        self.last={}
        self.gc_start={}
        self.row=None
        self.recent=[]
        self.pending={}
        self.done=-1
        self.dropped=0
        self.stop=False
        threading.Thread(target=self.worker,daemon=True,name='slow16').start()
        gc.callbacks.append(self.callback)
    def callback(self,phase,info):
        try:
            if self.row is None:return
            g=info['generation']
            if phase=='start':self.gc_start[g]=time.monotonic_ns()
            elif g in self.gc_start:self.row['gc'].append([g,(time.monotonic_ns()-self.gc_start.pop(g))/1e6,info.get('collected')])
        except Exception:pass
    def begin(self,s):
        try:
            self.events=[]
            self.row=dict(step=s,start_ns=time.time_ns(),gc=[],rank=self.rank,node=self.host,dropped=self.dropped,auto_gc=gc.isenabled())
            self.start=time.monotonic_ns()
            self.cpu=cpu()
            self.retry=self.cuda.memory_stats().get('num_alloc_retries')
        except Exception:self.row=None
    def mark(self,k,n=None):
        if self.row is None:return
        try:
            t=time.time_ns()
            ev=None
            if k not in ('sync_start','sync_end'):
                try:
                    ev=self.cuda.Event(enable_timing=True)
                    ev.record()
                except Exception:ev=None
            self.events.append((k,t,ev,n))
        except Exception:pass
    def end(self,arm,ac,fetch,skip):
        try:
            r=self.row
            self.row=None
            if r is None:return
            ms=(time.monotonic_ns()-self.start)/1e6
            c=cpu()
            r.update(ms=ms,ips=1024000/ms,wall_jump=abs((time.time_ns()-r['start_ns'])/1e6-ms)>1,
                     profile='%s/keep%s/overlap%s/AC%s/bf16/256M/1024'%(*arm,ac),
                     skip=skip,warmup=r['step']<=self.initial+self.c['warmup'],fetch_ms=fetch*1000,
                     schedule_ms=(c[0]-self.cpu[0])/1e6 if c[0]!=None and self.cpu[0]!=None else None,
                     voluntary=c[1]-self.cpu[1],involuntary=c[2]-self.cpu[2],
                     gc_ms=sum(e[1] for e in r['gc']))
            try:
                m=self.cuda.memory_stats()
                r.update(alloc_peak=m.get('allocated_bytes.all.peak'),reserved_peak=m.get('reserved_bytes.all.peak'),
                         retries=m['num_alloc_retries']-self.retry)
            except Exception:pass
            self.q.put_nowait((r,self.events))
        except Exception:self.dropped+=1
    def close(self):
        self.stop=True
        if self.callback in gc.callbacks:gc.callbacks.remove(self.callback)
    def worker(self):
        while not self.stop:
            try:
                r,events=self.q.get(timeout=2)
                self.process(r,events)
            except queue.Empty:pass
            except Exception:self.dropped+=1
    def process(self,r,events):
        s=r['step']
        r['clock_error_ms']=clock() if not r['wall_jump'] else None
        r['ar']=[]
        if self.rank%8==0:r['ib']=ports(self.last)
        starts={}
        for k,t,e,n in events:
            phase,edge=k.split('_')
            if edge=='start':
                starts[phase]=(t,e,n)
                continue
            if phase not in starts:continue
            t0,e0,num=starts.pop(phase)
            gpu=None
            try:
                if e0 and e and e.query() and e0.query():gpu=e0.elapsed_time(e)
            except Exception:pass
            if phase=='ar':
                r['ar'].append([t0,num,gpu,(t-t0)/1e6])
            elif phase=='sync':r['sync_ms']=(t-t0)/1e6
            else:
                key=phase+'_ms'
                v=r.get(key,0)
                r[key]=v+gpu if gpu!=None and v!=None else None
        if r['ar'] and all(a[2]!=None for a in r['ar']):r['ar_stream_ms']=sum(a[2] for a in r['ar'])
        ok=not (r['skip'] or r['warmup'] or r['ips']<self.c['threshold'] or r['ms']>1000*self.c['seconds'])
        r['baseline']=baseline(self.hist,r,ok)
        self.buf.append(r)
        if s==self.initial+2 or s%64==self.rank%64:
            live=self.root/'live'
            live.mkdir(mode=0o700,exist_ok=True,parents=True)
            atomic(live/('%03d.json'%self.rank),dict(rank=self.rank,node=self.host,step=s,at=time.time(),ar=len(r['ar']),ib=sum(x!=None for x in r.get('ib',{}).values()),gpu=r.get('ar_stream_ms')!=None,clock=r['clock_error_ms'],dropped=self.dropped,auto_gc=r['auto_gc']))
        flag=self.root/'trigger.json'
        if self.rank==0:
            why=self.det.update(s,r['ms'],r['skip'])
            if why:
                self.root.mkdir(mode=0o700,exist_ok=True,parents=True)
                (self.root/str(s)).mkdir(exist_ok=True)
                msg=dict(step=s,reason=why,at_ns=time.time_ns())
                recent=[x for x in self.recent if x['step']>=s-32]
                self.recent=recent+[msg]
                atomic(flag,dict(msg,recent=self.recent))
        if (not self.rank or s%4==self.rank%4) and flag.exists():
            for msg in json.loads(flag.read_text())['recent']:
                if msg['step']>self.done:self.pending[msg['step']]=msg
        for step,msg in list(self.pending.items()):
            if s>=step+self.c['after']:
                rows=[x for x in self.buf if step-self.c['before']<=x['step']<=step+self.c['after']]
                atomic(self.root/str(step)/('%03d.json'%self.rank),dict(trigger=msg,rows=rows))
                self.done=step
                del self.pending[step]

class Null:
    def mark(self,*a):pass
    begin=end=close=mark
def create(cfg,rank,step,cuda):
    try:
        return Recorder(cfg['training']['slowdown'],rank,step,cuda,Path(os.environ['GIGA_RUN_LOG_DIR'])/'slow16')
    except Exception:return Null()
