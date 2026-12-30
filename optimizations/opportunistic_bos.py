"""Finite independent PFS/BOS quotas. BOS is admitted only after CPU decode.

Ranks choose locally from decoded BOS or their normal PFS stream. The trainer
already synchronizes end-of-data before running backward. When only some
ranks have a real batch left, the others participate with zero loss.
"""
from bisect import bisect_right
from collections import deque
from itertools import accumulate
import copy
import math
import queue
import random
import threading
import time

import numpy as np

from data.samplers.bucket_sampler import BucketBatchSampler
from optimizations.ready_data_stream import ReadyDataStream,ConsumptionCursor,REQUEST_KEY,_request_tag,TaggedDataError


def safe_bos_failure(exc):
    # PrefetchFailure messages are created locally from sanitized worker codes
    # and cache limits. Never serialize arbitrary SDK exception text.
    from data.sdk.async_cache import PrefetchFailure
    if isinstance(exc, PrefetchFailure):
        return f"PrefetchFailure: {str(exc)[:512]}"
    return type(exc).__name__


class DataQuotaExhausted(RuntimeError):
    category='quota_exhausted'


def is_optional(data):
    cfg=getattr(data,'bos_config',{})
    options=cfg.get('async_prefetch',{})
    return bool(options.get('enabled',False)) and options.get('mode','pfs_backed')=='pfs_backed'


def split_indices(data, mapping, include_bos=True):
    records=data.records
    columnar=hasattr(records,'sources_table') and hasattr(records,'read_columns')
    if columnar:
        bos_source=np.asarray([str(name).startswith('bos:') for name in records.sources_table()],dtype=bool)
    read_source_ids = getattr(records, 'read_source_ids', None)
    dtype = np.int32 if len(records) <= 2**31 else np.int64
    pfs,bos={},{}
    for bucket,values in mapping.items():
        local,remote=[],[]
        for start in range(0,len(values),262144):
            indices = np.asarray(values[start:start+262144], dtype=dtype)
            if columnar:
                source_ids = read_source_ids(indices) if read_source_ids else records.read_columns(indices)[0]
                mask = bos_source[source_ids]
            else:
                mask = np.asarray([records[int(i)]['image_path'].startswith('bostar://')
                                   for i in indices], dtype=bool)
            if (~mask).any():local.append(indices[~mask])
            if include_bos and mask.any():remote.append(indices[mask])
        if local:pfs[bucket]=np.concatenate(local)
        if remote:bos[bucket]=np.concatenate(remote)
    return pfs,bos


class UniqueBosSampler(BucketBatchSampler):
    """Full global batches, without borrowing, wrapping or repeated indices."""
    def _counts(self):
        return {k:len(v)//(self._batch_size_for_bucket(k)*self.world_size)
                for k,v in self.bucket_indices.items() if self._weight_value(k)>0}
    def __len__(self):return sum(self._counts().values())
    def __init__(self, *args, **kwargs):
        super().__init__(*args, packed_indices=True, **kwargs)
        self.node_plan = None

    def seed_for_epoch(self, epoch):
        return self.seed + epoch if self.randomize_order_on_start else self.seed

    def __iter__(self):
        counts = self._counts()
        keys = list(counts)
        starts = [0, *accumulate(counts.values())]
        if self.node_plan is not None:
            pools, order = self.node_plan
        else:
            from data.samplers.bos_epoch_plan import build_arrays
            sizes = {key: self._batch_size_for_bucket(key) for key in self.bucket_indices}
            arrays = build_arrays(self.bucket_indices, sizes, starts[-1], self.world_size,
                                  self.seed_for_epoch(self.epoch), self.tar_locality_order,
                                  self.sort_keys_fn, self._tar_read_columns_fn)
            pools = {key: next(arrays)[1] for key in self.bucket_indices}
            order = next(arrays)[1]
        for ordinal in order[self.start_batch:]:
            bucket = bisect_right(starts, ordinal) - 1
            key = keys[bucket]
            j = int(ordinal) - starts[bucket]
            size = self._batch_size_for_bucket(key)
            start = (j * self.world_size + self.rank) * size
            yield self._sort_batch(pools[key][start:start+size].tolist())


class IndependentQuotaSampler:
    """Training budget is the sum of two independent finite batch plans."""
    def __init__(self,data,max_epochs,**kwargs):
        pfs,bos=split_indices(data,data.bucket_indices)
        if not pfs:raise ValueError('PFS-backed BOS requires a nonempty PFS dataset')
        self.pfs=BucketBatchSampler(pfs,**kwargs)
        self.bos=UniqueBosSampler(bos,**kwargs)
        if not len(self.pfs):raise ValueError('PFS-backed BOS requires full PFS batches')
        self.max_epochs=int(max_epochs)
        self.optional_bos_policy={'version':1,'mode':'pfs_backed','max_epochs':self.max_epochs,
                                  'pfs_batches':len(self.pfs),'bos_batches':len(self.bos),
                                  'bos_tail_or_disabled_samples':sum(map(len,bos.values()))-sum(
                                      n*self.bos._batch_size_for_bucket(k)*self.bos.world_size for k,n in self.bos._counts().items())}
        self.bucket_indices=data.bucket_indices
        for name in ('seed','rank','world_size','batch_size','bucket_batch_sizes','weights',
                     'randomize_order_on_start','max_repeat_per_epoch','sort_keys_fn'):
            setattr(self,name,getattr(self.pfs,name))
        self.tar_locality_order=None
        # PFS fallback candidates must never include an unready BOS image.
        self.pfs_mode_indices = split_indices(data, getattr(data, 'mode_bucket_indices', data.bucket_indices), include_bos=False)[0]
    def __len__(self):return len(self.pfs)+len(self.bos)
    def set_start_batch(self,offset,epoch=0):self.start_batch=offset;self.epoch=epoch
    def configure_tar_locality(self,policy,read_columns_fn=None):
        if policy and (policy.get('activation_batch',0) or policy.get('activation_epoch',0)):
            raise ValueError('PFS-backed BOS requires locality active from epoch zero; use a new data phase')
        self.pfs.configure_tar_locality(policy,read_columns_fn)
        self.bos.configure_tar_locality(policy,read_columns_fn)
        self.tar_locality_order=self.pfs.tar_locality_order


def approximate_mixed_state(sampler, saved, microbatches, signature):
    """Preserve the configured step budget, estimating each lane independently.

    A prefix of the serialized plan is not a prefix of chronological delivery.
    Use the old fleet's aggregate consumption mix when the plan is resized.
    No request identities or per-rank usage references survive a resize.
    """
    pfs, bos = len(sampler.pfs), len(sampler.bos)
    length = pfs + bos
    epoch, used = divmod(microbatches, length)
    # Same split as next_batch's target when no compatible accounting exists.
    local = used - used * bos // length
    basis = 'planned_mix'
    ranks = (saved or {}).get('rank_cursors', [])
    if ranks and len(ranks) == saved.get('world_size') and epoch == 0:
        local_seen = total_seen = 0
        for rank in ranks:
            policy = rank.get('optional_bos', {}).get('policy', {})
            if (policy.get('mode') != 'pfs_backed' or rank.get('epoch') != 0
                    or rank.get('future_epochs')):
                break
            old_pfs, old_bos = policy['pfs_batches'], policy['bos_batches']
            if old_pfs + old_bos != rank['epoch_length']:
                raise ValueError('Inconsistent optional BOS quota metadata')
            c = ConsumptionCursor(0, rank['epoch_length'], rank['batch_offset'],
                                  rank.get('consumed_ranges', []))
            for start, end in [(0, c.frontier), *c.ranges]:
                total_seen += end - start
                local_seen += max(0, min(end, old_pfs) - start)
        else:
            if total_seen:
                local = (used * local_seen + total_seen // 2) // total_seen
                basis = 'saved_rank_mix'
    local = max(used - bos, min(local, used, pfs))
    remote = used - local
    # Contiguous ranges must be folded into the frontier.
    frontier = used if local == pfs else local
    ranges = [[pfs, pfs + remote]] if remote and local < pfs else []
    state = ConsumptionCursor(epoch, length, frontier, ranges).state_dict()
    state.update(version=2, stream_kind='ready_first', epoch_length=length,
                 sampler_signature=signature, future_epochs=[])
    return state, local, remote, basis


def _lane_state(state,offset,length,epochs,signature):
    """Project the combined request ledger onto a lane; no prefetched work counts."""
    if not length:return None,0
    states={int(state['epoch']):state,**{int(s['epoch']):s for s in state.get('future_epochs',())}}
    first=int(state['epoch']);result=[];remaining=0
    for epoch in range(first,epochs):
        saved=states.get(epoch,{'batch_offset':0,'consumed_ranges':[]})
        intervals=[(0,int(saved['batch_offset'])),*saved.get('consumed_ranges',())]
        consumed=[]
        for start,end in intervals:
            a,b=max(start,offset)-offset,min(end,offset+length)-offset
            if b>a:consumed.append([a,b])
        frontier=0;ranges=[]
        for a,b in sorted(consumed):
            if a<=frontier:frontier=max(frontier,b)
            else:ranges.append([a,b])
        c=ConsumptionCursor(epoch,length,frontier,ranges)
        remaining+=length-frontier-sum(b-a for a,b in ranges)
        result.append(c.state_dict())
    while result and result[0]['batch_offset']==length:result.pop(0)
    if not result:return None,0
    return dict(result[0],version=2,stream_kind='ready_first',sampler_signature=signature,
                epoch_length=length,future_epochs=result[1:]),remaining


class OptionalBosStream(ReadyDataStream):
    optional_bos=True
    def __init__(self,data,sampler,training_cfg,logger,epoch=0,batch_offset=0,resume_state=None,
                 signature=None,collate_fn=None):
        self.data,self.sampler,self.training_cfg,self.logger=data,sampler,training_cfg,logger
        self.signature=signature
        state=resume_state or {'epoch':epoch,'batch_offset':batch_offset,'consumed_ranges':[]}
        self.cursor=ConsumptionCursor(state['epoch'],len(sampler),state['batch_offset'],state.get('consumed_ranges',()))
        self._future={int(s['epoch']):ConsumptionCursor(s['epoch'],len(sampler),s['batch_offset'],s.get('consumed_ranges',()))
                      for s in state.get('future_epochs',())}
        self.last_request=None;self.last_fetch_seconds=0.;self._warm_buffer=deque()
        self.quota_exhausted=False;self._closed=False;self._stop=threading.Event()
        options = data.bos_config.get('async_prefetch', {})
        decoded_capacity = options.get('decoded_queue_batches', 2)
        if type(decoded_capacity) is not int or decoded_capacity <= 0:
            raise ValueError('Invalid BOS async_prefetch.decoded_queue_batches')
        self._bos_queue = queue.Queue(decoded_capacity)
        self._bos_pending=None;self._bos_error=None;self._bos_stream=None
        self._bos_thread=None;self._pfs_stream=None
        self._bos_retry_at = 0.
        self._bos_restarts = 0
        self._bos_deferred = 0
        self._bos_last_failure = None
        self._recovery_min = float(options.get('recovery_min_seconds', 30))
        self._recovery_max = float(options.get('recovery_max_seconds', 300))
        if not 0 < self._recovery_min <= self._recovery_max or not math.isfinite(self._recovery_max):
            raise ValueError('Invalid optional BOS recovery delay')
        if collate_fn is None:
            from data.lmdb_dataset import collate_image_batch
            collate_fn=collate_image_batch
        pstate,self._pfs_remaining=_lane_state(state,0,len(sampler.pfs),sampler.max_epochs,signature)
        bstate,self._bos_remaining=_lane_state(state,len(sampler.pfs),len(sampler.bos),sampler.max_epochs,signature)
        # Separate data objects: the background cache-only setting cannot alter PFS.
        pfs_data=copy.copy(data);pfs_data.mode_bucket_indices=sampler.pfs_mode_indices
        if self._pfs_remaining:
            self._pfs_stream=ReadyDataStream(pfs_data,sampler.pfs,training_cfg,logger,
                                            resume_state=pstate,signature=signature,collate_fn=collate_fn)
        if self._bos_remaining:
            self._bos_thread = threading.Thread(target=self._produce_bos, args=(bstate, collate_fn),
                                                name='optional-bos-decode', daemon=True)
            self._bos_thread.start()

    def _new_bos_stream(self, state, collate_fn):
        from optimizations.bos_ready_stream import BosReadyDataStream
        data = copy.copy(self.data)
        data.bos_config = copy.deepcopy(self.data.bos_config)
        data.bos_config['concurrency_per_node'] = int(
            data.bos_config.get('async_prefetch', {}).get('download_concurrency_per_node', 2))
        bcfg = dict(self.training_cfg, num_workers=1, dataloader_prefetch_factor=1, prefetch_factor=1)
        return BosReadyDataStream(data, self.sampler.bos, bcfg, self.logger, resume_state=state,
                                  signature=self.signature, collate_fn=collate_fn, background_poll=True)

    def _close_bos_stream(self):
        stream = self._bos_stream
        if stream is not None:
            stream.close()
            self._bos_stream = None

    def _produce_bos(self, resume_state, collate_fn):
        from optimizations.bos_ready_stream import BosNotReady
        remaining = self._bos_remaining
        delay = self._recovery_min
        try:
            while remaining and not self._stop.is_set():
                published_request = None
                try:
                    stream = self._bos_stream = self._new_bos_stream(resume_state, collate_fn)
                    while remaining and not self._stop.is_set():
                        try:
                            batch = stream.next_batch()
                        except BosNotReady:
                            self._stop.wait(.01)
                            continue
                        except TaggedDataError as exc:
                            if exc.category != 'bos_deferred':
                                raise
                            # The producer advances past the bad request this
                            # run. The training ledger never sees the tag.
                            published_request = stream.last_request
                            self._bos_deferred += 1
                            remaining -= 1
                            if self._bos_deferred <= 5 or self._bos_deferred % 100 == 0:
                                self.logger.warning('BOS batch deferred; quota retained: %s', exc)
                            continue
                        epoch, offset = _request_tag(batch)
                        batch[REQUEST_KEY] = (epoch, offset + len(self.sampler.pfs))
                        while not self._stop.is_set():
                            try:
                                self._bos_queue.put(batch, timeout=.1)
                                break
                            except queue.Full:
                                pass
                        published_request = stream.last_request
                        remaining -= 1
                        if self._bos_error is not None:
                            self.logger.info('Optional BOS recovered and produced a decoded batch')
                            self._bos_error = None
                            delay = self._recovery_min
                except Exception as exc:
                    if self._stop.is_set():
                        break
                    self._bos_error = self._bos_last_failure = safe_bos_failure(exc)
                    stream = self._bos_stream
                    if stream is not None:
                        pending = stream.last_request is not None and stream.last_request != published_request
                        resume_state = stream.state_dict(pending_batch=pending)
                    # Preserve successfully queued batches and restart only
                    # the private producer state. Training never waits here.
                    self._close_bos_stream()
                    wait = min(self._recovery_max, delay + random.uniform(0., delay * .25))
                    self._bos_retry_at = time.monotonic() + wait
                    self.logger.warning('Optional BOS background failure (%s); retry in %.1fs; PFS continues',
                                        self._bos_error, wait)
                    if self._stop.wait(wait):
                        break
                    self._bos_retry_at = 0.
                    self._bos_restarts += 1
                    delay = min(self._recovery_max, delay * 2)
        except Exception as exc:
            self._bos_error = self._bos_last_failure = safe_bos_failure(exc)
            self.logger.warning('Optional BOS recovery could not complete (%s); PFS continues', self._bos_error)
        finally:
            self._bos_retry_at = 0.
            try:
                self._close_bos_stream()
            except Exception as exc:
                self.logger.warning('Optional BOS cleanup failed (%s)', safe_bos_failure(exc))

    def _consume(self,batch):
        epoch,offset=_request_tag(batch)
        if epoch<self.cursor.epoch or epoch>=self.sampler.max_epochs:
            raise ValueError('Optional data request outside finite epoch budget')
        for e in range(self.cursor.epoch+1,epoch+1):
            self._future.setdefault(e,ConsumptionCursor(e,len(self.sampler)))
        cursor=self.cursor if epoch==self.cursor.epoch else self._future[epoch]
        cursor.consume(offset);self.last_request=(epoch,offset)
        if offset<len(self.sampler.pfs):self._pfs_remaining-=1
        else:self._bos_remaining-=1
        if min(self._pfs_remaining,self._bos_remaining)<0:raise ValueError('Optional data quota exceeded')
        return batch

    @staticmethod
    def padding_batch():
        # A small synthetic input keeps DP collectives aligned at the tail.
        # It never enters the data cursor, metrics or loss normalization.
        return {'pixel_values': np.zeros((1, 3, 1, 256, 256), dtype=np.float32),
                'captions': [''], '_optional_bos_padding': True}

    def defer_batch(self,batch):
        if batch.get('_optional_bos_padding'):
            return
        epoch,offset=_request_tag(batch)
        cursor=self.cursor if epoch==self.cursor.epoch else self._future[epoch]
        cursor.unconsume(offset)
        if offset<len(self.sampler.pfs):self._pfs_remaining+=1
        else:self._bos_remaining+=1
        self._warm_buffer.appendleft(batch)

    def next_batch(self):
        if self._warm_buffer:return self._consume(self._warm_buffer.popleft())
        if self._bos_pending is None:
            try:self._bos_pending=self._bos_queue.get_nowait()
            except queue.Empty:pass
        planned_pfs=len(self.sampler.pfs)*self.sampler.max_epochs
        planned_bos=len(self.sampler.bos)*self.sampler.max_epochs
        consumed=planned_pfs+planned_bos-self._pfs_remaining-self._bos_remaining
        bos_consumed=planned_bos-self._bos_remaining
        target=((consumed+1)*planned_bos)//(planned_pfs+planned_bos)
        # PFS has priority until the planned BOS share earns a slot. Missed BOS
        # slots accumulate credit, but never make the PFS lane wait.
        eligible=self._pfs_remaining==0 or bos_consumed<target
        if eligible and self._bos_pending is not None:
            batch = self._bos_pending
            self._bos_pending = None
            return self._consume(batch)
        if not self._pfs_remaining:
            raise DataQuotaExhausted('Local PFS quota exhausted; no decoded BOS batch ready')
        try:batch=self._pfs_stream.next_batch()
        except Exception as exc:
            raise TaggedDataError((self.cursor.epoch,0),{'category':'executor_bug',
                                  'message':f'PFS backing stream failed ({type(exc).__name__})'}) from None
        return self._consume(batch)

    def wait_ready(self,min_batches,timeout_seconds):
        # Keep PFS-backed startup nonblocking. A BOS-only resume has no
        # fallback: wait for one decoded batch without advancing the cursor.
        if self._pfs_stream is None:
            if not self._bos_remaining:
                return {'ready':True,'ready_batches':0,'target_batches':0,'bos_waited':False}
            if self._bos_pending is None:
                try:
                    self._bos_pending = self._bos_queue.get(timeout=max(0., timeout_seconds))
                except queue.Empty:
                    return {'ready':False,'ready_batches':0,'target_batches':1,'bos_waited':True}
            return {'ready':True,'ready_batches':1,'target_batches':1,'bos_waited':True}
        return dict(self._pfs_stream.wait_ready(min_batches,timeout_seconds),bos_waited=False)

    def state_dict(self,pending_batch=False,unconsumed_batches=()):
        if isinstance(pending_batch, dict) and pending_batch.get('_optional_bos_padding'):
            pending_batch = None
        batches = [batch for batch in unconsumed_batches
                   if not isinstance(batch, dict) or not batch.get('_optional_bos_padding')]
        state=super().state_dict(pending_batch,batches)
        state['optional_bos']={'policy':self.sampler.optional_bos_policy,'background_failure':self._bos_error,
                               'deferred_batches':self._bos_deferred, 'producer_restarts':self._bos_restarts,
                               'early_end':self.quota_exhausted}
        return state

    def metrics(self):
        return {'data/bos_optional_remaining_rank0':float(self._bos_remaining),
                'data/pfs_remaining_rank0':float(self._pfs_remaining),
                'data/bos_optional_ready_batches_rank0':float(self._bos_queue.qsize()+bool(self._bos_pending)),
                'data/bos_deferred_batches_rank0':float(self._bos_deferred),
                'data/bos_producer_restarts_rank0':float(self._bos_restarts),
                'data/bos_recovery_wait_seconds_rank0':max(0., self._bos_retry_at-time.monotonic()),
                'data/bos_optional_failed_rank0':float(self._bos_error is not None)}

    def summary(self,pending_batch=None,unconsumed_batches=()):
        state=self.state_dict(pending_batch,unconsumed_batches)
        _,pfs_left=_lane_state(state,0,len(self.sampler.pfs),self.sampler.max_epochs,self.signature)
        _,bos_left=_lane_state(state,len(self.sampler.pfs),len(self.sampler.bos),self.sampler.max_epochs,self.signature)
        return dict(planned_pfs_batches=len(self.sampler.pfs)*self.sampler.max_epochs,
                    planned_bos_batches=len(self.sampler.bos)*self.sampler.max_epochs,
                    unconsumed_pfs_batches=pfs_left,unconsumed_bos_batches=bos_left,
                    bos_failure=self._bos_error, bos_last_failure=self._bos_last_failure,
                    bos_deferred_batches=self._bos_deferred, bos_producer_restarts=self._bos_restarts,
                    ended_early=self.quota_exhausted)

    def restart(self):
        raise RuntimeError('Optional stream requires checkpoint restart, not cursor guessing')

    def close(self):
        if self._closed:return
        self._closed=True;self._stop.set()
        if self._bos_thread is not None:
            self._bos_thread.join(timeout=15)
        elif self._bos_stream is not None:
            self._bos_stream.close()
        if self._pfs_stream is not None:self._pfs_stream.close()
