"""Collective checks for the isolated communication test. Use outside timing."""
import torch
import torch.distributed as dist
from overlap185 import allowance,clean
from reduce185 import ReductionAudit

def gather(x):
    if dist.get_world_size()<16 or dist.get_world_size()%8:raise RuntimeError("unexpected replay size")
    out=torch.empty((dist.get_world_size(),*x.shape),device=x.device,dtype=x.dtype)
    dist.all_gather_into_tensor(out.view(-1),x.contiguous().view(-1))
    return out

def decision(all_votes):
    if all_votes.shape!=(dist.get_world_size(),9) or not torch.all(all_votes[:,0]==1):
        raise RuntimeError("unsupported or dirty ZeRO-2 on at least one rank")
    if not torch.all(all_votes[:,2:]==all_votes[0,2:]):
        raise RuntimeError("ranks disagree on window or bucket configuration")
    return bool(torch.all(all_votes[:,1]==1))

def admit(engine,seq,k,mode,free,peak,device):
    vote=[0]*9
    try:
        z=clean(engine)
        if (not z.postscale_gradients and not z.overlap_comm and
            z.sequence_parallel_size==1 and dist.get_world_size(z.dp_process_group)==dist.get_world_size()
            and torch.cuda.current_stream()!=z.reduction_stream):
            vote=[1,int(allowance(engine,free,peak)),seq,k,int(mode),engine.global_steps,
                  engine.gradient_accumulation_steps(),len(z.ipg_buckets),z.reduce_bucket_size]
    except (AttributeError,RuntimeError,TypeError,ValueError):
        pass
    return decision(gather(torch.tensor(vote,device=device,dtype=torch.int64)))

def metrics(samples,epsilon):
    # [rank, before/after, sample]. Average and bound FP roundoff against L1.
    if samples.ndim!=3 or samples.shape[:2]!=(dist.get_world_size(),2) or samples.shape[-1]==0:
        raise ValueError("invalid gradient sample")
    if not torch.isfinite(samples).all():raise ValueError("nonfinite gradient sample")
    before,after=samples.double().unbind(1)
    expected=before.mean(0)
    err=(after[0]-expected).abs()
    l1=before.abs().mean(0)
    # Keep the original 16-rank acceptance threshold even at larger world sizes.
    u=epsilon*0.5
    bound=(15*u/(1-15*u)+u)*l1+1e-36
    return dict(sample_count=err.numel(),sample_error=err.max().item(),
                sample_ratio=(err/bound).max().item(),
                sample_bad=int(not torch.all(after==after[0]) or
                               not l1.any() or (err>bound).any()))

def sample(x):
    return x.detach().reshape(-1)[::max(1,x.numel()//257)][:257].clone()

class CheckedAudit(ReductionAudit):
    def start(self,*args,**kwargs):
        self.samples=[]
        self.epsilon=0.
        self.numeric=None
        super().start(*args,**kwargs)

    def observe(self,tensor,communication_data_type):
        # Use update 4 for numerical sampling. Keep update 6 spans unperturbed.
        check=(self.micro==4*self.gas-1 and tensor.numel()>0)
        if check:
            x=sample(tensor)
            self.epsilon=max(self.epsilon,torch.finfo(tensor.dtype).eps,
                             torch.finfo(communication_data_type).eps)
        result=super().observe(tensor,communication_data_type)
        if check:self.samples.append((x,sample(result)))
        return result

    def verify_gradient(self,device):
        # Call after update 4 on every rank after a full CUDA synchronization.
        lengths=gather(torch.tensor([sum(x.numel() for x,_ in self.samples),
                                    len(self.samples),self.epsilon,self.micro-4*self.gas],
                                    dtype=torch.float64,device=device))
        if lengths[0,0]==0 or not torch.all(lengths==lengths[0]) or lengths[0,3]!=0:
            raise RuntimeError("inconsistent reduction probes")
        pairs=torch.stack([torch.cat(values).float() for values in zip(*self.samples)])
        merged=gather(pairs)
        self.numeric=metrics(merged,self.epsilon)
        if self.numeric['sample_bad']:
            before,after=merged.double().unbind(1)
            err=(after[0]-before.mean(0)).abs()
            u=self.epsilon*0.5
            bound=(15*u/(1-15*u)+u)*before.abs().mean(0)+1e-36
            print('REDUCE_FAIL',dist.get_rank(),self.numeric,'different',int((after!=after[0]).sum()),'nonzero',int(before.count_nonzero()),'outside',int((err>bound).sum()),'index',int((err/bound).argmax()),flush=True)
        self.samples.clear()
        if self.numeric['sample_bad']:raise RuntimeError("gradient reduction mismatch")

    def stop(self):
        result=super().stop()
        if self.numeric is None:raise RuntimeError("missing gradient audit")
        return {**result,**self.numeric}

@torch.no_grad()
def ema_before(ema):
    return ema.updates,[sample(t) for t in ema.shadow]

@torch.no_grad()
def ema_after(ema,engine,snapshot):
    steps,old=snapshot
    errors=[]
    for prior,avg,param in zip(old,ema.shadow,engine.optimizer.single_partition_of_fp32_groups,strict=True):
        if avg.dtype!=torch.float32 or param.dtype!=torch.float32 or avg.shape!=param.shape:
            raise RuntimeError("EMA format mismatch")
        if prior.numel():
            expected=prior.lerp(sample(param),1-ema.decay)
            errors.append((expected-sample(avg)).abs().max())
    delta=torch.stack(errors).max()
    bad=(ema.updates!=steps+1 or engine.global_steps!=ema.updates)
    return torch.stack([delta,delta.new_tensor(float(bad))])
