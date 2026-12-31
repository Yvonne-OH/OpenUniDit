"""Cross-rank selection of a complete, already decoded update. Main thread owns all votes."""
import queue, threading, time
from concurrent.futures import ThreadPoolExecutor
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
        self.decoded_cap=stream.options['decode_window']
        if stream.options.get('split_ready_batches'):
            if self.pool is None:raise ValueError('split queues require async native standby')
            from data.sdk.split_ready14 import Decoded
            self.items=Decoded(stream._dispatcher.dual)
            self.decoded_cap=sum(self.items.credits.capacity)//4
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
        if self.pool is not None:self.pool.shutdown(wait=True,cancel_futures=True)
        self.thread.join(timeout=5)
        if self.thread.is_alive():raise RuntimeError('bucket receiver did not shut down')
        self.items.clear()

    def _vote(self,values):
        if not self.distributed:return values
        v=torch.tensor(values,device=self.device,dtype=torch.int32)
        dist.all_reduce(v,op=dist.ReduceOp.MIN)
        return v.tolist()

    def _standby(self,tag,original):
        reserve=self.stream.data.reserve185
        for attempt in range(2):
            group=self.world+10000
            if not self.rank:
                try:group=reserve.assign(tag,original,attempt)
                except Exception:group=-1
            group=self._vote([group])[0]
            if not 0<=group<reserve.capacity:raise RuntimeError('native PFS allocation failed or exhausted')
            ok=1
            try:batch=reserve.load(self.stream,group)
            except RECOVERABLE:ok=0
            except Exception:ok=-1
            status=self._vote([ok])[0]
            if status<0:raise RuntimeError('native PFS configuration or executor failed')
            if status:
                if not self.rank:self.stream.logger.warning('READY185 standby tag=%s original=%s actual=%s group=%d',tag,original,reserve.groups[group][0],group)
                return tag,batch,None
        raise RuntimeError('native PFS standby failed twice')

    def _load_native(self,group):
        # No training RNG or collectives in this worker. Native-only reserve.
        try:
            reserve=self.stream.data.reserve185
            b=reserve.load(self.stream,group)
            k=reserve.groups[group][0]
            _,_,_,h,w=b['pixel_values'].shape
            if h!=w or k!=f'{w}_square' or b['pixel_values'].shape[:3]!=(4,3,1):
                raise ValueError('standby batch shape')
            return 1,b
        except RECOVERABLE:
            return -1,None
        except Exception:
            return -2,None

    def _schedule(self,tag,original,attempt):
        # The only owner of the immutable assignment ledger runs its IO off-thread.
        # No worker issues a collective or advances the cursor.
        reserve=self.stream.data.reserve185
        future=self.pool.submit(reserve.assign,tag,original,attempt) if self.rank==0 else None
        self.native=(tag,attempt,None,future,time.monotonic())

    def select(self):
        stream=self.stream
        c=stream.cursor
        order=stream.sampler.order
        first=c.frontier
        end=min(first+self.width,c.length,(first//self.period+1)*self.period)
        until=time.monotonic()+self.limit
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
            except Exception as exc:self.error=exc
            # Fixed length, even when a rank has bad state. MIN makes missing
            # dominate bad until every peer has released its decode pins.
            local=[-2 if i>=end or i not in self.items else (-1 if self.items[i][2] else 1)
                   for i in range(first,first+self.width)]
            # 0 pending, 1 complete, negative retry/fatal. Only the main
            # thread votes. Every rank takes the same branch on this result.
            code=0
            pending=2**30
            allocation=pending
            if self.native is not None:
                tag,attempt,group,future,begun=self.native
                if tag!=(c.epoch,first):
                    self.error=RuntimeError('stale pending replacement')
                elif group is None:
                    if self.rank==0 and future.done():
                        try:
                            allocation=future.result(timeout=0)
                            if type(allocation)!=int or not 0<=allocation<stream.data.reserve185.capacity:
                                allocation=-1
                        except Exception:
                            allocation=-1
                elif future.done():
                    try:code=future.result(timeout=0)[0]
                    except Exception:code=-2
                else:code=-3
            status,low,neg,ready,assigned,*states=self._vote([
                int(self.error is None and time.monotonic()<until),first,-first,code,allocation]+local)
            if not status or low!=-neg:
                raise RuntimeError('global ready vote failed, timed out or cursor diverged') from self.error
            states=states[:end-first]
            self.common_ready=states.count(1)
            if self.pool is not None and states[0]==-1:
                if ready==-2:raise RuntimeError('native configuration or executor failed')
                if self.native is None:
                    self._schedule((c.epoch,first),order[first],0)
                elif group is None:
                    if assigned!=pending:
                        if not 0<=assigned<stream.data.reserve185.capacity:
                            raise RuntimeError('invalid native allocation')
                        self.native=(tag,attempt,assigned,self.pool.submit(self._load_native,assigned),begun)
                elif ready==-1:
                    if attempt:raise RuntimeError('native PFS standby failed twice')
                    # Join before retry. No overlap between native decoders.
                    future.result(timeout=0)
                    self._schedule(tag,order[first],1)
                elif ready==1:
                    batch=future.result(timeout=0)[1]
                    self.native=None
                    self.items.pop(first)
                    if not self.rank:
                        stream.logger.warning('READY185 standby tag=%s original=%s actual=%s group=%d elapsed=%.3f alternatives=%d',tag,order[first],stream.data.reserve185.groups[group][0],group,time.monotonic()-begun,self.common_ready)
                    return tag,batch,None
                if not self.common_ready:
                    time.sleep(.015)
                    continue
            picked=choose(order,first,states)
            if picked is not None:
                if picked!=first and not self.rank:
                    stream.logger.info('READY185 switch frontier=%d requested=%s tag=%d actual=%s',first,order[first],picked,order[picked])
                return self.items.pop(picked)
            if states[0]==-1:
                # All peers released this exact request. No intact alternate currently ready.
                out=self._standby((c.epoch,first),order[first])
                self.items.pop(first)
                return out
            time.sleep(.015)
