"""Opt-in mixed-resolution training only. No scheduler, synthetic rows or weights."""
from collections import deque
from pathlib import Path
import json
import torch
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
EXTRA_HD = ('896x1120','864x1152','1152x864','1216x832')
KEYS = ('1280x720', '1024_square', '1920x1088', '2048_square')


def _delivery_signature(batch,cursor):
    # Only consensus uses the slot. CFG and the checkpoint cursor retain
    # the actual tag. Negative codes cannot collide with a normal delivery.
    pair=batch.get('__pair185__')
    if pair is None:return cursor
    base,slot=pair
    if batch.get('__ready_request__')!=(cursor[0],cursor[1]-1) or cursor[1]-1 not in (base,base+1) or slot not in (0,1) or base<0:
        return cursor[0],0
    return cursor[0],-(2*base+slot+1)


def subset(batch, start, size):
    if len(batch['captions']) != 4 or len(batch['pixel_values']) != 4 or 'references' in batch:
        raise ValueError('expected four T2I samples')
    part = dict(batch)
    for key in ('captions','pixel_values','image_paths','is_edit','sample_metadata','__tar_uris__'):
        if key in part:
            if len(part[key]) != 4:
                raise ValueError('bad batch field '+key)
            part[key] = part[key][start:start+size]
    return part


def split(batch, cursor, policy):
    h,w = batch['pixel_values'].shape[-2:]
    name = f'{w}_square' if w == h else f'{w}x{h}'
    if name not in policy['buckets']:
        raise ValueError(f'unexpected size {name}')
    profile = policy['profiles'].get(name)
    b = profile['micro_batch'] if profile else policy['legacy_micro_batch']
    # A full loader request is the atomic resume unit. Each sub-batch gets
    # a separate reproducible CFG seed. Keep original ordering and metadata.
    parts = [(subset(batch,i,b), (cursor[0],(cursor[1]-1)*4+i+1)) for i in range(0,4,b)]
    return name, parts


def ordered(stream):
    """Only advance the inherited ledger after the next tag is available."""
    expected = (stream.cursor.epoch, stream.cursor.frontier)
    q = stream._warm_buffer
    while True:
        for i,(tag,_,_) in enumerate(q):
            if tuple(tag)==expected:
                q.rotate(-i)
                return
        if len(q)>=8:
            raise RuntimeError('decode reordering limit exceeded, restart from the saved cursor')
        q.append(next(stream.iterator))


def routes(device, module, rank, profiles):
    from optimizations.ac185 import check
    from optimizations.check_tail4_accum import check_accumulation
    from optimizations.check_fa185 import check_gpu
    from optimizations.check_combined185 import gpu_check
    from optimizations.shape4_185 import gpu_routes
    from parity10 import gpu_check as down
    from diagnostic.qkv6.parity6 import gate as layout
    from gate16 import gate
    from gate19 import gate as vector
    from plan24 import norm_ok, eligible, ARMS
    from norm15 import probe
    from locality185 import every
    if not module._FA3 or dist.get_world_size()<16 or dist.get_world_size()%8:
        raise RuntimeError('FA3 and at least two full eight-GPU nodes required')
    refs = json.loads((HERE/'anchors.json').read_text())
    with torch.random.fork_rng(devices=[device.index]):
        check(device)
        if (check_gpu(device)!=(3,3) or gpu_check(device)!=(3,)*4 or
                check_accumulation(device)!=4 or down(device)!=(4,18)):
            raise RuntimeError('BF16 operator parity failed')
        shapes = gpu_routes(device,module,refs,rank)
        a = layout(device,module,refs,shapes,rank)
        b = layout(device,module,{k:[*r[:6],not r[6],*r[7:]] for k,r in refs.items()},shapes,rank)
        if not a[1] or not b[1]:
            raise RuntimeError('1024 planar QKV parity failed')
        from diagnostic.qkv6.parity6 import check_path
        edges=(0,1,31,63,64,127,128,129,239,255,256,511,512,1023,2047,2048)
        for name in EXTRA_HD:
            if name not in profiles:
                continue
            p=profiles[name]
            w,h=p['width'],p['height']
            if (f'{w}x{h}'!=name or w%16 or h%16 or w*h>1024**2 or
                    p['micro_batch']!=2 or p['attention_shape']!='off' or p['qk_kernel']!='original'):
                raise ValueError('shape profile mismatch '+name)
            sizes=tuple((w//16)*(h//16)+edges[(rank+7*j)%16] for j in range(2))
            status=check_path(device,module,sizes,'off')
            code=torch.tensor(status,device=device,dtype=torch.int32)
            dist.all_reduce(code,op=dist.ReduceOp.MAX)
            if int(code.item()):
                raise RuntimeError('planar QKV parity failed '+name)
        ok = set()
        if KEYS[2] in profiles:
            if not every(torch,device,norm_ok(probe(device,rank)) and a[2] and b[2]):
                raise RuntimeError('1920 layout or norm parity failed')
            _,codes = gate(device,module,3,rank)
            ok = {i for i,v in enumerate(codes) if not v}
            if KEYS[3] in profiles:
                results = [None]*dist.get_world_size()
                dist.all_gather_object(results,vector(device,module,rank))
                ok = eligible(ARMS,ok,dict(enumerate(results)))
                if 3 not in ok or not shapes[3]:
                    raise RuntimeError('2048 vector/FA3 not admitted')
            if 2 not in ok:
                raise RuntimeError('1920 mode3 not admitted')
    dist.barrier()
    torch.cuda.empty_cache()
    return ok


class Policy:
    def __init__(self, cfg, engine, device, rank, module, vae, dtype, encoder, logger):
        from models.packed_dit import SequenceLayout
        from optimizations.shape4_185 import Router
        from optimizations.tail4_185 import bind_tail
        from switch10 import switch
        from gate16 import TrialSwitch
        from overlap185 import clean
        from gc24_candidate import supported, AlignedMajor
        if not __debug__ or dtype!=torch.bfloat16 or not engine.module.packed_dit or vae.training:
            raise RuntimeError('unsupported training path')
        self.policy = dict(cfg['fast_185'],buckets=cfg['dataset']['buckets'])
        self.e, self.dev, self.log, self.rank = engine, device, logger, rank
        self.vae, self.dtype = vae, dtype
        self.gdn = encoder._giga_reference_graph_cache
        self.gc = None
        if cfg.get('replay_185',{}).get('round')=='r14' and supported():
            self.gc = AlignedMajor
        self.major = None
        self.stream = torch.cuda.Stream(device=device)
        self.copies = deque()
        self.verified = set()
        z=clean(engine)
        self.default=torch.cuda.current_stream(device)
        if (z.overlap_comm or z.postscale_gradients or z.sequence_parallel_size!=1
                or dist.get_world_size(z.dp_process_group)!=dist.get_world_size() or self.default==z.reduction_stream):
            raise RuntimeError('unexpected ZeRO-2 settings')
        self.expected = sum(p.numel() for group in z.bit16_groups for p in group if p.requires_grad)
        approved = routes(device,module,rank,self.policy['profiles'])
        self.ff = bind_tail(engine.module.blocks)
        self.project = switch(engine.module)
        self.router = Router(SequenceLayout,module)
        self.qkv = TrialSwitch(module,engine.module.blocks,approved)
        self.budgets = {}
        self.sequences = {}
        self.seen = set()
        self.original = z.gradient_reduction_w_predivide
        z.gradient_reduction_w_predivide = self.reduce
        self.busy = False
        self.pending_name = None

    def close(self):
        if self.major is not None:
            self.major.close()
        self.e.optimizer.gradient_reduction_w_predivide = self.original

    def split_request(self,raw):
        if raw[0] is None:
            raise RuntimeError('missing input')
        self.pending_name, parts=split(*raw[:2], self.policy)
        return parts

    def prefetch(self,fetch,tokenize,order):
        raw=fetch(0)
        parts=self.split_request(raw)
        plan=order(parts,None,tokenize)
        return deque([raw]),plan,(plan[0].batch,plan[0].cursor)

    @torch.no_grad()
    def stage(self,plan):
        if self.copies:
            raise RuntimeError('unconsumed prefetch')
        p=self.policy['profiles'].get(self.pending_name)
        if p is None:
            return
        self.stream.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(self.stream):
            for item in sorted(plan,key=lambda x:x.source_index):
                pixels=torch.from_numpy(item.batch['pixel_values']).pin_memory().to(self.dev,non_blocking=True)
                # Only the deterministic posterior crosses the update boundary.
                post=self.vae.encode(pixels.to(self.dtype)).latent_dist if p['prefetch']=='vae' else None
                self.copies.append((item.batch,pixels,post))

    @torch.no_grad()
    def encode(self,batch):
        if not self.copies:
            pixels=torch.from_numpy(batch['pixel_values']).to(self.dev)
            return pixels,self.vae.encode(pixels.to(self.dtype)).latent_dist
        src,pixels,post=self.copies.popleft()
        if src is not batch:
            raise RuntimeError('prefetch order mismatch')
        stream=torch.cuda.current_stream(self.dev)
        stream.wait_stream(self.stream)
        pixels.record_stream(stream)
        if post is None:
            post=self.vae.encode(pixels.to(self.dtype)).latent_dist
        for tensor in vars(post).values():
            if torch.is_tensor(tensor) and tensor.is_cuda:
                tensor.record_stream(stream)
        if self.name not in self.verified:
            original=torch.from_numpy(batch['pixel_values']).to(self.dev)
            eager=self.vae.encode(original.to(self.dtype)).latent_dist
            if not torch.equal(pixels,original) or not torch.equal(post.parameters,eager.parameters):
                raise RuntimeError('pixel/posterior mismatch')
            self.verified.add(self.name)
        return pixels,post

    def begin(self,raw,staged,step):
        from optimizations import window185
        from consensus185 import gather
        from overlap185 import clean, allowance
        from vec19 import Pair19
        from norm15 import Fused
        if self.busy:
            raise RuntimeError('incomplete previous update')
        name,parts = split(*raw,self.policy)
        if staged is not None:
            if name!=self.pending_name:
                raise RuntimeError('lookahead changed bucket')
            parts=[(x.batch,x.cursor) for x in sorted(staged,key=lambda x:x.source_index)]
        self.name=name
        key=self.policy['buckets'].index(name)
        signature=torch.tensor([step,*_delivery_signature(*raw),key,len(parts)],device=self.dev,dtype=torch.long)
        if not torch.all(gather(signature)==signature) or _delivery_signature(*raw)[1]==0:
            raise RuntimeError('ranks disagree on step, data cursor or bucket')
        e=self.e
        z=clean(e)
        self.busy=True
        self.start=e.micro_steps
        self.p=p=self.policy['profiles'].get(name)
        self.gas=len(parts)
        b=4//self.gas
        e.set_train_micro_batch_size(b)
        e.set_train_batch_size(4*dist.get_world_size())
        z.gradient_accumulation_steps=self.gas
        if e.gradient_accumulation_steps()!=self.gas or e.train_batch_size()!=4*dist.get_world_size():
            raise RuntimeError('wrong global batch')
        group = '1280x720' if name=='720x1280' else '1024_square' if name in EXTRA_HD else name
        k=KEYS.index(group) if p else None
        ac=p['checkpoint_blocks'] if p else self.policy['legacy_checkpoint_blocks']
        m=e.module
        m.activation_checkpointing=bool(ac)
        m._ac_block_ids=frozenset(round(i*36/ac) for i in range(ac))
        self.ff(p['ffn_mode'] if p else 'none',m._ac_block_ids)
        self.qkv.op=Pair19.apply if k==3 else Fused.apply
        self.qkv.configure(bool(p and p['planar_qkv']),k=k,fused=bool(p and p['qk_kernel']!='original'))
        self.router.configure(k if p and p['attention_shape']=='single' else None,b)
        window185.begin(m,p['fa3_keep'] if p else 0)
        self.n=0
        overlap=False
        if p:
            rows=b*window185.TOKEN_LIMITS[k]
            # First measure without FFN retention, then with it, before allowing overlap.
            free,peak=self.budgets.get((name,0),(0.,0.))
            extra=rows*(11520 if k==3 else 3840)*2*1.35*p['ffn_keep']/2**30
            if min(free-6.25,69.5-peak)>=extra:
                self.n=p['ffn_keep']
            self.project(p['ffn_projection'],self.n,rows)
            if k!=3:
                m._attention_cache.max_rows=rows
            free,peak=self.budgets.get((name,self.n),(0.,0.))
            overlap=bool(self.n and p['overlap_comm'] and free>=6.75 and peak<=69 and allowance(e,free,peak))
        else:
            self.project('down',0,1)
            free,peak=self.budgets.get((name,0),(0.,0.))
            overlap=bool(self.policy['legacy_overlap_comm'] and free>=6.75 and peak<=69 and allowance(e,free,peak))
        self.bucket=z.reduce_bucket_size
        self.arm=(name,self.n,overlap)
        self.verify=self.arm not in self.seen or step%100==0
        vote=torch.tensor([self.n,int(overlap),self.bucket,int(self.verify)],device=self.dev)
        if not torch.all(gather(vote)==vote):
            raise RuntimeError('inconsistent retention/overlap/bucket')
        z.overlap_comm=overlap
        self.ar_calls=self.ar_elements=0
        self.entries=[]
        self.samples=[]
        self.eps=0.
        self.retries=torch.cuda.memory_stats()['num_alloc_retries']
        self.fallbacks=self.gdn.fallbacks
        torch.cuda.reset_peak_memory_stats()
        if self.gc and self.major is None:
            self.major=self.gc(True,48,width=1920).__enter__()
        if self.rank==0 and self.arm not in self.seen:
            self.log.info('185 route=%s micro=%d gas=%d AC=%d FFN_keep=%d overlap=%s',name,b,self.gas,ac,self.n,overlap)
        return parts

    def before_update(self,ema):
        from consensus185 import ema_before
        from locality185 import CopyStream
        self.previous_ema=ema.updates
        self.snapshot=ema_before(ema) if self.verify else None
        self.producer=CopyStream(self.e,torch.cuda) if self.verify else None

    def micro(self,i):
        self.index=i
        self.e.set_gradient_accumulation_boundary(i+1==self.gas)

    def reduce(self,tensor,communication_data_type):
        from consensus185 import sample
        probe=self.verify and self.index==self.gas-1 and tensor.numel()
        if tensor.numel():
            self.entries.append((tensor.numel(),str(communication_data_type)))
        if probe:
            from overlap185 import verify_buffers
            if not self.samples:
                verify_buffers(self.e,self.arm[2])
            stream=self.e.optimizer.reduction_stream if self.arm[2] else self.default
            if torch.cuda.current_stream()!=stream:
                raise RuntimeError('unexpected reduction stream')
            before=sample(tensor)
            self.eps=max(self.eps,torch.finfo(tensor.dtype).eps,torch.finfo(communication_data_type).eps)
        if tensor.numel(): self.diag.mark('ar_start',tensor.numel())
        out=self.original(tensor,communication_data_type)
        if tensor.numel(): self.diag.mark('ar_end')
        self.ar_calls+=int(tensor.numel()>0)
        self.ar_elements+=tensor.numel()
        if probe:
            self.samples.append((before,sample(out)))
        return out

    def backward_done(self):
        from consensus185 import gather,metrics
        if sum(n for n,_ in self.entries)!=self.expected:
            raise RuntimeError('missing gradient elements')
        key=(self.name,self.n,self.bucket)
        if self.sequences.setdefault(key,self.entries)!=self.entries:
            raise RuntimeError('gradient reduction order changed')
        self.entries=[]
        if self.verify and self.index==self.gas-1:
            torch.cuda.synchronize()
            sizes=gather(torch.tensor([len(self.samples),sum(a.numel() for a,_ in self.samples)],
                                      device=self.dev,dtype=torch.long))
            if not self.samples or not torch.all(sizes==sizes[0]):
                raise RuntimeError('inconsistent gradient sample shapes')
            pairs=torch.stack([torch.cat(v).float() for v in zip(*self.samples)])
            if metrics(gather(pairs),self.eps)['sample_bad']:
                raise RuntimeError('gradient reduction mismatch')
            self.samples.clear()

    def check_prefetch(self, next_plan):
        # stage() rejects leftovers before adding the next update. Only those
        # exact objects in original sample order may survive finish().
        profile = self.policy['profiles'].get(self.pending_name) if next_plan is not None else None
        if profile is None:
            if self.copies:
                raise RuntimeError('unconsumed prefetch at step boundary')
            return
        expected = sorted(next_plan, key=lambda item: item.source_index)
        n = profile['gradient_accumulation']
        if len(self.copies) != n or [i.source_index for i in expected] != list(range(n)):
            raise RuntimeError('next prefetch count or indices mismatch')
        for entry,(src,_,post) in zip(expected,self.copies,strict=True):
            if src is not entry.batch or (post is not None) != (profile['prefetch']=='vae'):
                raise RuntimeError('next prefetch identity or posterior mismatch')

    def finish(self,samples,step,ema,loss,*,next_plan):
        from optimizations import window185
        from consensus185 import gather
        import math
        e=self.e
        if (e.micro_steps!=self.start+self.gas or samples!=4*dist.get_world_size() or ema is None or
                ema.updates!=self.previous_ema+1 or not math.isfinite(loss)):
            raise RuntimeError(f'incomplete update or nonfinite loss: micro={e.micro_steps-self.start}/{self.gas} samples={samples}/{4*dist.get_world_size()} ema={getattr(ema,"updates",None)}/{self.previous_ema+1} finite={math.isfinite(loss)}')
        self.check_prefetch(next_plan)
        if self.verify:
            from consensus185 import ema_after
            measured=self.producer.finish()
            if measured['foreign_streams'] or not measured['producer_calls']:
                raise RuntimeError('unexpected gradient producer stream')
            error=ema_after(ema,e,self.snapshot)
            if not torch.isfinite(error).all() or error[0]!=0:
                raise RuntimeError('EMA sample mismatch')
        if self.p:
            m=e.module
            c=m._attention_cache
            n=self.n*self.gas
            tail=(36-len(m._ac_block_ids))*self.gas if self.p['ffn_mode']=='remat' else 0
            calls=(36+len(m._ac_block_ids))*self.gas
            if (self.qkv.calls!=calls*int(self.p['planar_qkv']) or
                    self.qkv.fused_calls!=calls*int(self.p['qk_kernel']!='original') or
                    self.router.calls!=calls*int(self.p['attention_shape']=='single')):
                raise RuntimeError('attention dispatch mismatch')
            if (window185.counts(m,1,self.gas)['attn_bad'] or
                    (getattr(c,'mm_saved',0),getattr(c,'mm_reused',0))!=(n,n) or
                    self.ff.counts!=[tail,tail]):
                raise RuntimeError('SAC reuse mismatch')
        if self.ar_elements!=self.expected*self.gas:
            raise RuntimeError("incomplete native ZeRO-2 communication")
        # With both native IPG buffers released, restore the baseline before any validation/save.
        if (e.optimizer.ready_for_gradients or any(x.buffer or x.params or x.elements or x.grads
                                                for x in e.optimizer.ipg_buckets.values())):
            raise RuntimeError("ZeRO-2 buffers still in use at update boundary")
        e.optimizer.overlap_comm=False
        peak=torch.cuda.max_memory_allocated()/2**30
        free=(torch.cuda.mem_get_info()[0]+torch.cuda.memory_reserved()-torch.cuda.max_memory_allocated())/2**30
        stats=gather(torch.tensor([free,peak,torch.cuda.memory_stats()['num_alloc_retries']-self.retries,
                                  self.gdn.fallbacks-self.fallbacks],device=self.dev))
        free,peak=stats[:,0].min().item(),stats[:,1].max().item()
        if not torch.isfinite(stats).all() or free<5 or peak>71 or stats[:,2].any():
            raise RuntimeError(f'185 memory guard free={free} peak={peak} GiB')
        # The stock encoder runs the original reference function for long captions.
        # Never truncate a caption or credit that update for memory admission.
        fallbacks=int(stats[:,3].sum().item())
        if fallbacks and self.rank==0:
            self.log.warning('185 step=%d GDN reference fallbacks=%d, exclude from benchmarks',step,fallbacks)
        if self.rank==0 and (self.verify or step%20==0):
            self.log.info('185 step=%d route=%s keep=%d overlap=%s free_min=%.3f peak_max=%.3f GiB',
                          step,*self.arm,free,peak)
        if not self.arm[2] and not fallbacks:
            old=self.budgets.get((self.name,self.n),(float('inf'),0.))
            self.budgets[self.name,self.n]=(min(free,old[0]),max(peak,old[1]))
        self.seen.add(self.arm)
        e._completed185=e.micro_steps
        self.busy=False
        # Validation can use a different resolution and a different batch size.
        self.router.configure(None)
        self.qkv.configure(False)
        self.ff('none',())
        m=e.module
        m._retain_attention_ids=frozenset()
        m._attention_cache=None
        self.project('down',0,1)
        if self.major:
            self.major.advance(self.major.step+1)
            if self.major.fallback or self.major.step==48:
                if self.major.fallback:
                    self.gc=None
                self.major.close()
                self.major=None
