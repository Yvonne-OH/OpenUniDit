"""Job-only CPU affinity. Derive locality from the driver's PCI address, never the local rank."""
from pathlib import Path
import os,re
from locality185 import cpus
from locality6_185 import PCILocalCPU as PriorCPU, canonical_pci, context_bus

def pci_local(bus,allowed,tree=Path('/sys')):
    d,b,s,f=canonical_pci(bus)
    if d>65535:raise ValueError('PCI domain')
    addr=f'{d:04x}:{b:02x}:{s:02x}.{f}'
    dev=tree/'bus/pci/devices'/addr
    def text(path):
        return path.read_text(encoding='ascii').strip()
    if text(dev/'vendor').lower()!='0x10de':raise ValueError('PCI vendor')
    node=text(dev/'numa_node')
    if not re.fullmatch('0|[1-9][0-9]{0,3}',node):raise ValueError('unknown NUMA node')
    local=cpus(text(tree/'devices/system/node'/('node'+node)/'cpulist'))
    mask=local & allowed
    if len(mask)<16 or not mask<allowed:raise ValueError('no strict subset')
    hint=dev/'local_cpulist'
    if hint.is_file() and (cpus(text(hint))&allowed)!=mask:raise ValueError('PCI node disagreement')
    return int(node),mask

class PCILocalCPU(PriorCPU):
    def __init__(self,torch,device):
        super().__init__(torch,device)
        self.smi_phase=self.phase
        self.numa_node=None
        smi_local=self.local
        self.local=set()
        if self.index is None:return
        try:
            self.phase='pci_node'
            bus=context_bus(torch.cuda.current_device())
            node,mask=pci_local(bus,self.allowed)
            if smi_local and mask!=smi_local:
                self.phase='conflict'
                return
            self.numa_node=node
            self.local=mask
            self.phase='probe'
            try:self.use(True)
            finally:self.use(False)
            self.phase='ready'
        except Exception:
            self.local=set()
            if os.sched_getaffinity(0)!=self.allowed:raise
    def report(self,yes):
        return dict(**super().report(yes),smi_phase=self.smi_phase,numa_node=self.numa_node)
