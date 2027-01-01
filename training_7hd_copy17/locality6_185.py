"""Experiment-only local CPU affinity. Verify the actual CUDA context by PCI address."""
import ctypes
import re
import subprocess
import os
from locality185 import LocalCPU, cpus, device_index

def canonical_pci(raw):
    m=re.fullmatch(r'([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])',raw.strip())
    if not m:raise ValueError('PCI format')
    d,b,s,f=(int(n,16) for n in m.groups())
    if s>31:raise ValueError('PCI device range')
    return d,b,s,f

def pci_index(bus,devices):
    wanted=canonical_pci(bus)
    entries={}
    for line in devices.strip().splitlines():
        i,address=line.split(',')
        if not i.strip().isdigit() or int(i) in entries:raise ValueError('index format')
        entries[int(i)]=canonical_pci(address)
    matches=[i for i,v in entries.items() if v==wanted]
    if len(matches)!=1:raise ValueError('ambiguous PCI address')
    return matches[0]

def context_bus(expected):
    # Read the active context on this thread without creating or changing it.
    driver=ctypes.CDLL('libcuda.so.1')
    current=driver.cuCtxGetDevice
    current.argtypes=[ctypes.POINTER(ctypes.c_int)]
    current.restype=ctypes.c_int
    dev=ctypes.c_int(-1)
    if current(ctypes.byref(dev)) or dev.value!=expected:raise ValueError('unexpected CUDA ordinal')
    bus=ctypes.create_string_buffer(32)
    query=driver.cuDeviceGetPCIBusId
    query.argtypes=[ctypes.c_char_p,ctypes.c_int,ctypes.c_int]
    query.restype=ctypes.c_int
    if query(bus,len(bus),dev.value):raise ValueError('PCI lookup')
    return bus.value.decode('ascii')

def cpu_set(index,topo,allowed):
    head,=[s for s in topo.splitlines() if 'CPU Affinity' in s]
    columns=head.split('CPU Affinity',1)[0].split()
    key='GPU'+str(index)
    if columns.count(key)!=1:raise ValueError('topology header')
    row,=[s.split() for s in topo.splitlines() if s!=head and s.split()[:1]==[key]]
    if row[1+columns.index(key)]!='X':raise ValueError('topology diagonal')
    local=cpus(row[len(columns)+1]) & allowed
    return local if len(local)>=16 and local<allowed else set()

def smi(*args):
    return subprocess.check_output(['nvidia-smi',*args],text=True,timeout=6,stderr=subprocess.DEVNULL)

class PCILocalCPU(LocalCPU):
    def __init__(self,torch,device):
        self.allowed=os.sched_getaffinity(0)
        self.index=None
        self.local=set()
        self.phase='context'
        try:
            ordinal=torch.cuda.current_device()
            want=device if isinstance(device,int) else device.index
            if ordinal!=want:raise ValueError('device mismatch')
            bus=context_bus(ordinal)
            self.phase='pci'
            index=pci_index(bus,smi('--query-gpu=index,pci.bus_id','--format=csv,noheader'))
            self.phase='uuid'
            uid=getattr(torch.cuda.get_device_properties(device),'uuid',None)
            if uid is not None:
                if isinstance(uid,bytes) and len(uid)==16:uid=uid.hex()
                idx=device_index(str(uid),smi('--query-gpu=index,uuid','--format=csv,noheader'))
                if idx is not None and idx!=index:raise ValueError('conflicting GPU identity')
            self.index=index
            self.phase='topology'
            local=cpu_set(index,smi('topo','-m'),self.allowed)
            if not local:
                self.phase='no_subset'
                return
            self.phase='probe'
            self.local=local
            try:self.use(True)
            finally:self.use(False)
            self.phase='ready'
        except Exception:
            self.local=set()
            if self.phase=='uuid':self.index=None
            if os.sched_getaffinity(0)!=self.allowed:raise
    def report(self,yes):
        return dict(**super().report(yes),affinity_phase=self.phase,cpu_subset=len(self.local))

def mapping_ok(rows):
    # Using global rank modulo 8 as the physical GPU index is unsafe on remapped jobs.
    if len(rows)!=16:return False
    return (all(ready==1 for node,index,ready in rows) and
            {(node,index) for node,index,ready in rows}=={(n,i) for n in range(2) for i in range(8)})

def verify_topology(torch,device,node,local_cpu):
    v=torch.tensor([node,local_cpu.index if local_cpu.index is not None else -1,
                    int(bool(local_cpu.local))],dtype=torch.int64,device=device)
    out=[torch.empty_like(v) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(out,v)
    rows=torch.stack(out).cpu().tolist()
    return mapping_ok(rows)
