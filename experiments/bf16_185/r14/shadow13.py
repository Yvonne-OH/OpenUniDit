"""Shadow collectives on copies only, warmup step 3. No optimizer consumers."""
import torch
import torch.distributed as dist
from consensus185 import CheckedAudit
from math import isfinite

def owners(z,dtype,size):
    bucket=z.ipg_buckets[dtype]
    if bucket.has_moe_params:raise ValueError('unexpected MoE group')
    counts=[0]*16
    for group,index,pid in bucket.params:
        param=z.bit16_groups[group][index]
        offsets=sorted((int(z.grad_start_offset[group][r][pid]),int(r)) for r in z.param_to_partition_ids[group][pid])
        assert offsets[0][0]==0
        for (start,rank),(end,_) in zip(offsets,offsets[1:]+[(param.numel(),None)],strict=True):
            assert 0<=rank<16 and end>start
            counts[rank]+=end-start
    assert sum(counts)==size
    return counts

def inspect_shadow(report,gas):
    rows=report['buckets']
    assert gas in (2,4) and len(rows)==24 and sum(r[0] for r in rows)==5832520496
    for (n,ms,bad,err),counts in zip(rows,report['owners'],strict=True):
        assert len(counts)==16 and min(counts)>=0 and sum(counts)==n
        assert n>0 and n%16==0 and 0<=bad<=n//16 and isfinite(err) and err>=0
        assert len(ms)==4 and all(isfinite(t) and t>0 for t in ms)
    assert report['gas']==gas
    n,bad,err=report['delay']
    assert n==rows[0][0]//16 and 0<=bad<=n and isfinite(err) and err>=0
    return [sum(r[1][j] for r in rows) for j in range(4)]

def diff(a,b):
    return int((a.view(torch.int16)!=b.view(torch.int16)).sum().item()),float((a.float()-b.float()).abs().max().item())

class Shadow(CheckedAudit):
    def start(self,*args,**kw):
        super().start(*args,**kw)
        self.shadow=None
        self.shadow_on=False

    @torch.no_grad()
    def observe(self,tensor,communication_data_type):
        if not self.shadow_on or self.micro//self.gas!=2 or not tensor.numel():
            return super().observe(tensor,communication_data_type)
        j=self.micro%self.gas
        first=not self.entries
        if j and not first:return super().observe(tensor,communication_data_type)
        group=self.z.dp_process_group
        rank=dist.get_rank(group)
        n=tensor.numel()
        assert not self.mode and self.cuda.current_stream()==self.default
        assert tensor.dtype==communication_data_type==torch.bfloat16 and tensor.is_contiguous()
        assert n%16==0 and dist.get_world_size(group)==16 and self.z.sequence_parallel_size==1
        if self.shadow is None:self.shadow={'gas':self.gas,'buckets':[],'owners':[]}
        src=tensor.detach().view(-1)
        if first:
            ids=tuple(self.z.ipg_buckets[communication_data_type].params)
            assert ids
            if j==0:
                self.ids=ids
                self.local=src.clone()
            else:
                assert self.ids==ids and self.local.shape==src.shape
                self.local.add_(src)
        out=torch.empty(n//16,dtype=src.dtype,device=src.device)
        if not j:
            self.shadow['owners'].append(owners(self.z,communication_data_type,n))
            abba=[]
            for rs in (False,True,True,False):
                data=src.clone().div_(16)
                a,b=self.cuda.Event(enable_timing=True),self.cuda.Event(enable_timing=True)
                a.record()
                if rs:dist.reduce_scatter_tensor(out,data,group=group)
                else:dist.all_reduce(data,group=group)
                b.record()
                abba.append((a,b))
                del data
        result=super().observe(tensor,communication_data_type)
        part=result.view(16,-1)[rank]
        if not j:
            bad,err=diff(out,part)
            self.shadow['buckets'].append([n,[a.elapsed_time(b) for a,b in abba],bad,err])
        if first:
            if j==0:self.each=part.clone()
            else:self.each.add_(part)
            if j==self.gas-1:
                dist.reduce_scatter_tensor(out,self.local.div_(16),group=group)
                self.shadow['delay']=[out.numel(),*diff(out,self.each)]
                del self.local,self.each,self.ids
        return result
    def stop(self):
        r=super().stop()
        if self.shadow_on:inspect_shadow(self.shadow,self.gas)
        return dict(r,shadow13=self.shadow)
