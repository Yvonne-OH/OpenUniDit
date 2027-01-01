"""Vary only CPU scheduling locality of rank main thread and its new children."""
import os,re,time,subprocess
from math import isfinite
from budget10_185 import ROUND_SECONDS

def can_start(k,elapsed):
    # Relative to this replay only. Every rank must have time for a full window.
    return (0 <= k < 4 and isfinite(elapsed) and elapsed >= 0 and
            elapsed+(220,240,405,900)[k] < ROUND_SECONDS)

def cpus(text):
    cpuset=set()
    for r in text.split(','):
        if not re.fullmatch(r'\d+(-\d+)?',r):raise ValueError()
        lo,hi=int(r.split('-')[0]),int(r.split('-')[-1])
        if not 0<=lo<=hi<65536:raise ValueError()
        cpuset.update(range(lo,hi+1))
    return cpuset

def device_index(uuid,devices):
    norm=lambda u:u.lower().replace('gpu-','').replace('-','').strip()
    ident=norm(uuid)
    if not re.fullmatch('[0-9a-f]{32}',ident):return None
    gpu=[int(line.split(',')[0]) for line in devices.splitlines() if ',' in line and norm(line.split(',')[1])==ident]
    if len(gpu)!=1 or gpu[0]<0:return None
    return gpu[0]

def locality(uuid,devices,topo,allowed):
    idx=device_index(uuid,devices)
    if idx is None:return set()
    head=next(line for line in topo.splitlines() if 'CPU Affinity' in line)
    columns=head.split('CPU Affinity')[0].split()
    key='GPU'+str(idx)
    if key not in columns:return set()
    rows=[line.split() for line in topo.splitlines() if line!=head and line.split()[:1]==[key]]
    if len(rows)!=1 or rows[0][1+columns.index(key)]!='X':return set()
    local=cpus(rows[0][1+len(columns)]) & allowed
    return local if len(local)>=16 and local<allowed else set()

class LocalCPU:
    def __init__(self,torch,device):
        self.allowed=os.sched_getaffinity(0)
        self.local=set()
        self.index=None
        try:
            uuid=str(torch.cuda.get_device_properties(device).uuid)
            def run(*args):
                return subprocess.check_output(['nvidia-smi',*args],text=True,timeout=6,stderr=subprocess.DEVNULL)
            devices=run('--query-gpu=index,uuid','--format=csv,noheader')
            self.index=device_index(uuid,devices)
            self.local=locality(uuid,devices,run('topo','-m'),self.allowed)
            if self.local:
                try:self.use(True)
                finally:self.use(False)
        except Exception:
            self.local=set()
            if os.sched_getaffinity(0)!=self.allowed:raise
    def use(self,yes):
        wanted=self.local if yes else self.allowed
        if not wanted:raise RuntimeError('invalid affinity')
        if os.sched_getaffinity(0)!=wanted:os.sched_setaffinity(0,wanted)
        if os.sched_getaffinity(0)!=wanted:raise RuntimeError('affinity change')
    def report(self,yes):
        active=os.sched_getaffinity(0)
        if active!=(self.local if yes else self.allowed):raise RuntimeError('affinity drift')
        return dict(smi_index=self.index,cpu_local=yes,cpu_total=len(self.allowed),cpu_active=len(active))

def every(torch,device,flag):
    flag=torch.tensor([int(flag)],device=device,dtype=torch.int32)
    torch.distributed.all_reduce(flag,op=torch.distributed.ReduceOp.MIN)
    return bool(flag.item())

class CopyStream:
    """Check actual DeepSpeed IPG producer stream throughout warmup update 2."""
    attr='reduce_independent_p_g_buckets_and_remove_grads'
    def __init__(self,engine,cuda):
        self.z=engine.optimizer
        self.cuda=cuda
        self.train=cuda.current_stream()
        self.original=getattr(self.z,self.attr)
        self.prior=vars(self.z).get(self.attr)
        self.calls=0
        self.other=0
        setattr(self.z,self.attr,self.call)
    def call(self,*args,**kwargs):
        self.calls+=1
        self.other+=int(self.cuda.current_stream()!=self.train)
        return self.original(*args,**kwargs)
    def finish(self):
        if self.prior is None:delattr(self.z,self.attr)
        else:setattr(self.z,self.attr,self.prior)
        return dict(producer_calls=self.calls,foreign_streams=self.other)
