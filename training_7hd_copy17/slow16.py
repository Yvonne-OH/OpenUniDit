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

# THREAD25: observe existing progress markers only. Never call CUDA or distributed APIs.
import sys as _sys25

_FILES25 = frozenset(('train_giga_exp.py slow16.py async_cache.py async_download_worker.py '
    'runtime185.py dual_runtime185.py dual185.py split_ready14.py ready_switch185.py '
    'data_step_info.py video_decode.py cpu_plan16.py threading.py queue.py thread.py '
    '_base.py distributed_c10d.py serialization.py engine.py module.py functional.py '
    'autograd.py optimizer.py socket.py selectors.py subprocess.py connection.py '
    'queues.py dataloader.py contextlib.py checkpoint.py').split())
_FUN25 = frozenset(('main train next_training_batch fetch_microbatch prepare_microbatch '
    'encode_pixels encode_captions forward backward step _run run worker _worker '
    '_call_impl __call__ wait result get put join acquire release poll _poll read '
    'write recv send select _wait _feed _drain_releases process begin end mark '
    'all_reduce synchronize _bootstrap_inner finish submit load decode _load '
    'issue fill _dispatch _loop _worker_loop _next_data _fetch_mark').split())
_PHASE25 = frozenset(('begin read tensor reduce item before_fw before_bw fw_start fw_end '
    'bw_start bw_end sync_start sync_end optimizer_start optimizer_end ar_start ar_end').split())

def _task25(tid):
    base='/proc/self/task/%d/' % tid
    def read(key):
        with open(base+key,'rb') as f:return f.read(8192)
    s=read('stat').rsplit(b') ',1)[1].split()
    st=read('status').splitlines()
    sw=[int(x.split()[-1]) for x in st if x.startswith((b'voluntary_ctxt_switches:',b'nonvoluntary_ctxt_switches:'))]
    cpu,runq=map(int,read('schedstat').split()[:2])
    w=read('wchan').strip()
    chan=next((k for k in ('futex','io_schedule','folio_wait','filemap','poll','epoll','pipe','nanosleep','nvidia','wait_on_page','rpc_wait','sock','schedule_timeout') if k.encode() in w),'other')
    return dict(state=s[0].decode() if s[0] in b'RSDTIZ' else '?',wait=chan,
                counters=[cpu,runq,int(s[7]),int(s[9])]+sw)

def _frames25(main):
    # CPython: copy the registry without taking threading's global lock.
    active=threading._active.copy()
    frames=_sys25._current_frames()
    try:
        result=[]
        for ident in sorted(frames,key=lambda i:i!=main):
            if ident==threading.get_ident():continue
            t=active.get(ident)
            if t is None or not t.native_id:continue
            role='main' if ident==main else 'python'
            if ident!=main:
                for name in ('bos-ready-dispatch','slow16','standby-local','standby-replay','QueueFeederThread'):
                    if t.name==name or t.name.startswith(name+'_'):role=name;break
            stack=[]
            f=frames[ident]
            for _ in range(14):
                if f is None:break
                code=f.f_code
                file=code.co_filename.rsplit('/',1)[-1]
                func=code.co_name
                stack.append([file if file in _FILES25 else '?',func if func in _FUN25 else '?',f.f_lineno])
                f=f.f_back
            result.append(dict(tid=t.native_id,role=role,stack=stack))
            if len(result)>=32:break
        return result
    finally:
        frames.clear()

def _sample25(main,prev):
    rows=_frames25(main)
    current={}
    for row in rows:
        tid=row['tid']
        try:
            detail=_task25(tid)
            row.update(detail)
            v=current[tid]=detail['counters']
            if tid in prev:row['delta']=[a-b for a,b in zip(v,prev[tid])]
        except Exception:pass
    cg={}
    try:
        with open('/sys/fs/cgroup/cpu.stat','rb') as f:
            for line in f.read(1024).splitlines():
                k,v=line.split()
                if k in (b'nr_throttled',b'throttled_usec',b'nr_periods'):cg[k.decode()]=int(v)
    except Exception:pass
    return dict(at_ns=time.time_ns(),threads=rows,cpu_stat=cg),current

def _write25(root,rank,obj):
    raw=(json.dumps(obj,separators=(',',':'))+'\n').encode()
    if len(raw)>196608:return
    path=root/('threads25-%03d.jsonl'%rank)
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_APPEND|os.O_NOFOLLOW|os.O_NONBLOCK,0o600)
    try:
        if os.fstat(fd).st_size+len(raw)<=4194304:os.write(fd,raw)
    finally:os.close(fd)

def _marker25(rec):
    r=rec.row
    if r is None:return None
    tr=r.get('fetch_trace') or ()
    ev=rec.events
    return (int(r['step']),len(ev),ev[-1][0] if ev and ev[-1][0] in _PHASE25 else '-',
            len(tr),tr[-1][0] if tr and tr[-1][0] in _PHASE25 else '-')

"""Per-training-process health, metadata only. No device or distributed calls."""
import json
import os
from pathlib import Path
import threading
import time

_LIMIT = 2 * 1024 * 1024

def _status():
    result = {'threads': None, 'rss_mib': None}
    try:
        with open('/proc/self/status', 'rb') as f:
            for line in f:
                if line.startswith(b'Threads:'):
                    result['threads'] = int(line.split()[1])
                elif line.startswith(b'VmRSS:') and line.split()[-1] == b'kB':
                    result['rss_mib'] = int(line.split()[1]) / 1024
    except Exception:
        pass
    return result

def _counts(get_stream):
    # Match async_cache.poll. One count per admitted unique block key, never per ref.
    missing = dict(queued=None, inflight=None, retry_wait=None, pending=None)
    try:
        stream = get_stream()
        if getattr(stream, 'optional_bos', False):
            stream = stream._bos_stream
        pre = stream._dispatcher.prefetcher
        if pre.closed or not pre.node_download:
            return missing
        now = time.monotonic()
        busy = set(pre.inflight.copy().values())
        blocks = pre.blocks.copy()
        if not busy.issubset(blocks):
            return missing
        queued = delayed = 0
        for key, row in blocks.items():
            if key in busy or row['ready'] or 'failure' in row:
                continue
            if row['not_before'] <= now:
                queued += 1
            else:
                delayed += 1
        if (pre.closed or pre is not stream._dispatcher.prefetcher or
                set(pre.inflight.copy().values()) != busy or len(blocks) != len(pre.blocks)):
            return missing
        return dict(queued=queued, inflight=len(busy), retry_wait=delayed,
                    pending=queued + delayed + len(busy))
    except Exception:
        return missing

def _append(path, row):
    raw = (json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n').encode()
    if path.exists() and path.stat().st_size + len(raw) > _LIMIT:
        os.replace(path, path.with_suffix('.jsonl.1'))
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        os.write(fd, raw)
    finally:
        os.close(fd)

def _loop(stop, root, rank, get_step, get_stream, get_diag, main):
    pid = os.getpid()
    run = '%d-%d' % (time.time_ns(), pid)
    path = root / 'health28' / ('rank-%03d-%s.jsonl' % (rank, run))
    due = time.monotonic()
    last = previous = None
    next_capture = count = 0
    while not stop.is_set() and pid == os.getpid():
        try:
            now = time.monotonic()
            try:
                step = int(get_step())
            except Exception:
                step = None
            rec = mark = stamp = None
            try:
                rec = get_diag()
                mark = _marker25(rec)
                stamp = getattr(rec, 'start', None)
            except Exception:
                pass
            held = mark is not None and last == mark and previous == step
            advanced = None if previous is None or step is None else step > previous
            last, previous = mark, step
            row = dict(rank=rank, pid=pid, start_id=run, time_ns=time.time_ns(),
                       mono_ns=time.monotonic_ns(), step=step, advanced=advanced,
                       step_start_ns=stamp, same_marker=held, lag_ms=int(max(0,now-due)*1000),
                       **_status(), **_counts(get_stream))
            if held and now >= next_capture and count < 96 and not rec.stop:
                next_capture = now + 60
                count += 1
                try:
                    samples = []
                    prev = {}
                    for i in range(3):
                        if i and stop.wait(.25):return
                        if rec.stop or _marker25(rec) != mark:break
                        sample, prev = _sample25(main, prev)
                        samples.append(sample)
                    if samples:
                        _write25(rec.root,rank,dict(rank=rank,pid=pid,marker=mark,
                            observed_unchanged=True,wake_lag_ms=row['lag_ms'],samples=samples))
                except Exception:
                    pass
            if stop.wait((rank % 32) * .009):return
            path.parent.mkdir(mode=0o700, exist_ok=True)
            _append(path, row)
        except Exception:
            pass
        now = time.monotonic()
        due += 10 * max(1, int((now - due) // 10) + 1)
        stop.wait(max(0., due - now))

_health_thread = None
def start_health(cleanup, root, rank, get_step, get_stream, get_diag):
    global _health_thread
    stop = threading.Event()
    cleanup.callback(stop.set)
    th = threading.Thread(target=_loop, args=(stop, Path(root), int(rank), get_step, get_stream,
                          get_diag, threading.get_ident()), name='rank-health28', daemon=True)
    th.start()
    _health_thread = th
    return th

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
        self.thread25=_health_thread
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
            atomic(live/('%03d.json'%self.rank),dict(thread25=self.thread25 is not None and self.thread25.native_id is not None,rank=self.rank,node=self.host,step=s,at=time.time(),ar=len(r['ar']),ib=sum(x!=None for x in r.get('ib',{}).values()),gpu=r.get('ar_stream_ms')!=None,clock=r['clock_error_ms'],dropped=self.dropped,auto_gc=r['auto_gc']))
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
