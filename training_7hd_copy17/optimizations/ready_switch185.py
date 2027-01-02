"""Cross-rank selection of a complete, already decoded update. Main thread owns all votes."""
import queue, threading, time
from concurrent.futures import Future, ThreadPoolExecutor
import torch
import torch.distributed as dist
from data.datasets.reserve185 import RECOVERABLE

def choose(order, start, states):
    # 1=decoded on every rank, -2=missing on at least one rank,
    # -1=all arrived but at least one failed. Prefer the oldest intact request.
    if states[0]==1:return start
    ready=[start+j for j,x in enumerate(states) if x==1]
    return next((i for i in ready if order[i]!=order[start]),ready[0] if ready else None)

class ReadySwitch:
    def __init__(self,stream):
        self.stream=stream
        self.items={}
        self.inbox=queue.SimpleQueue()
        self.stop=threading.Event()
        self.width=stream.options.get('ready_tag_span',stream.options['decode_window'])
        self.period=int(stream.training_cfg['checkpointing_steps'])
        self.limit=float(stream.training_cfg.get('dataloader_timeout_seconds',180) or 180)
        self.distributed=dist.is_initialized()
        self.device='cuda' if self.distributed and dist.get_backend()=='nccl' else 'cpu'
        self.rank=dist.get_rank() if self.distributed else 0
        self.world=dist.get_world_size() if self.distributed else 1
        self.error=None
        self.native=None
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='native-pfs') if stream.options.get('warm_native') else None
        self.common_ready=0
        self.partner=None
        self.arrived={}
        self.serial=0
        self.saved_votes=self.reversed_pairs=self.bos_first=0
        self.decoded_cap=stream.options['decode_window']
        if stream.options.get('split_ready_batches'):
            if self.pool is None:raise ValueError('split queues require async native standby')
            from data.sdk.split_ready14 import Decoded
            self.items=Decoded(stream._dispatcher.dual)
            self.decoded_cap=sum(self.items.credits.capacity)//4
        from optimizations.dual_runtime185 import build
        self.dual=build(self)
        while stream._warm_buffer:self.inbox.put(stream._warm_buffer.popleft())
        self.thread=threading.Thread(target=self._receive,daemon=True,name='decoded-buckets')
        self.thread.start()

    def _receive(self):
        try:
            for raw in self.stream.iterator:
                if self.stop.is_set():return
                self.inbox.put(raw)
        except Exception as exc:
            if not self.stop.is_set():self.error=exc

    def close(self):
        self.stop.set()
        self.dual.close()
        if self.pool is not None:self.pool.shutdown(wait=True,cancel_futures=True)
        self.thread.join(timeout=5)
        if self.thread.is_alive():raise RuntimeError('bucket receiver did not shut down')
        self.items.clear()

    def _vote(self,values):
        if not self.distributed:return values
        v=torch.tensor(values,device=self.device,dtype=torch.int32)
        dist.all_reduce(v,op=dist.ReduceOp.MIN)
        return v.tolist()

    def _take(self,i,pair=None):
        self.arrived.pop(i,None)
        tag,batch,error=self.items.pop(i)
        if pair is not None:
            batch['__pair185__']=pair
        return tag,batch,error

    def select(self):
        stream=self.stream
        c=stream.cursor
        order=stream.sampler.order
        if self.partner is not None:
            # Both payloads passed the same MIN. The normal outer status
            # MAX still runs on every delivery, including local exceptions.
            stream._check_dispatcher()
            if self.error is not None:raise RuntimeError('paired receiver failed') from self.error
            base,i=self.partner
            if not c.contains(2*base+1-i) or c.contains(i):
                raise RuntimeError('paired cursor mismatch')
            self.partner=None
            self.saved_votes+=1
            if self.saved_votes==1 or self.saved_votes%32==0:
                stream.logger.info('PAIR185 rank=%d saved=%d reversed=%d bos_first=%d base=%d',
                    self.rank,self.saved_votes,self.reversed_pairs,self.bos_first,base,
                    extra={'file_only':True})
            return self._take(i,(base,1))
        first=c.frontier
        end=min(first+self.width,c.length,(first//self.period+1)*self.period)
        until=time.monotonic()+self.limit
        stalled=None
        dispatcher=getattr(stream,'_dispatcher',None)
        while True:
            try:
                stream._check_dispatcher()
                while not self.inbox.empty():
                    tag,batch,err=self.inbox.get_nowait()
                    e,i=tag
                    if e!=c.epoch or i in self.items or c.contains(i) or not first<=i<min(first+self.width,c.length):
                        raise ValueError('duplicate or stale decoded request')
                    if err is None:
                        x=batch['pixel_values']
                        h,w=x.shape[-2:]
                        actual=f'{w}_square' if w==h else f'{w}x{h}'
                        if x.shape[:3]!=(4,3,1) or order[i]!=actual:raise ValueError('wrong batch shape')
                    elif err['category']!='quarantine':raise ValueError('unhandled decode failure')
                    else:stream.logger.warning('READY185 quarantine rank=%d tag=%s cause=%s',self.rank,tag,err['message'])
                    self.items[i]=(tuple(tag),batch,err)
                    self.arrived[i]=self.serial
                    self.serial+=1
            except Exception as exc:self.error=exc
            # Fixed length, even when a rank has bad state. MIN makes missing
            # dominate bad until every peer has released its decode pins.
            local=[-2 if i>=end or i not in self.items else (-1 if self.items[i][2] else 1)
                   for i in range(first,first+self.width)]
            status,low,neg,*states=self._vote([
                (1+int(stalled is not None and time.monotonic()-stalled>=.25)
                 if self.error is None and time.monotonic()<until else 0),first,-first]+local)
            if not status or low!=-neg:
                raise RuntimeError('global ready vote failed, timed out or cursor diverged') from self.error
            states=states[:end-first]
            self.common_ready=states.count(1)
            # A slow head is still useful while another original tag is
            # globally ready. Let it finish with its pins and credits intact.
            if dispatcher is not None and getattr(dispatcher,'dual',None) is not None:
                if states[0]==-2 and not self.common_ready:
                    now=time.monotonic()
                    if stalled is None:stalled=now
                    # MIN=2 proves all ranks exceeded grace, in this same
                    # vote with zero common payloads. No extra collective.
                    if status==2 and dispatcher.blocked_frontier is None:
                        dispatcher.blocked_frontier=(c.epoch,first)
                        if not self.rank:
                            stream.logger.info('READY185 no_common frontier=%d grace_ms=%d fast32=1',first,int((now-stalled)*1000))
                else:
                    dispatcher.blocked_frontier=None
            # Spend already decoded same-bucket work before waiting on a failed head.
            # Bound bypass by original offsets; never cross the checkpoint fence.
            if states[0]==-1:
                intact=next((first+t for t,x in enumerate(states[:9]) if x==1 and
                    order[first+t]==order[first] and f'{c.epoch}-{first+t}' not in self.dual.latest),None)
                if intact is None and self.common_ready:
                    # Never spend standby while a primary can be consumed.
                    # Respect the existing tag window, checkpoint and ledger.
                    intact=next((first+t for t,x in enumerate(states) if x==1 and
                        f'{c.epoch}-{first+t}' not in self.dual.latest),None)
                if intact is not None:
                    self.dual.observe(first)
                    return self._take(intact)
            self.dual.observe(first,force=states[0]==-1)
            if states[0]==-1:
                tag=(c.epoch,first)
                group,batch=self.dual.replace(tag,order[first],stream)
                self.dual.frontier=first+1
                self.dual.fill()
                self._take(first)
                return tag,batch,None
            picked=choose(order,first,states)
            if picked is not None:
                if picked!=first and not self.rank:
                    stream.logger.info('READY185 switch frontier=%d requested=%s tag=%d actual=%s',first,order[first],picked,order[picked])
                # Only adjacent globally decoded successes in this checkpoint
                # interval. Never pair an outstanding ledger replacement.
                if (picked+1<end and states[picked+1-first]==1 and
                    order[picked]==order[picked+1] and
                    all(f'{c.epoch}-{i}-{a}' not in self.dual.log
                        for i in (picked,picked+1) for a in (0,1))):
                    # Prefer already decoded BOS, use native PFS to fill, then earlier local arrival.
                    def priority(j):
                        paths=self.items[j][1].get('image_paths',())
                        return -sum(x.startswith('bostar://') for x in paths),self.arrived[j]
                    left,right=priority(picked),priority(picked+1)
                    i=picked+int(right<left)
                    self.bos_first+=int(left[0]!=right[0])
                    self.reversed_pairs+=int(i!=picked)
                    self.partner=(picked,2*picked+1-i)
                    return self._take(i,(picked,0))
                return self._take(picked)
            time.sleep(.015)
