"""Opt-in PFS-priority dispatch of the original finite, tagged batch requests.

Network downloads never occupy decode workers. Scheduling is bounded lookahead,
not a promise that every PFS request in an epoch bypasses every stalled BOS one.
The inherited cursor records original batch IDs, independent of readiness order.
"""
import multiprocessing as mp
import os
import queue
from pathlib import Path
import time

import torch

from data.sdk.async_cache import (
    BlockPrefetcher, DeferredBosBatch, PrefetchFailure, ReadyDispatcher, new_cache, remove_cache,
)
from optimizations.ready_data_stream import (
    ReadyDataStream, ConsumptionCursor, _TaggedSampler, _TaggedDataset,
    TaggedDataError,
)


def validate_options(options):
    if type(options.get('enabled', False)) is not bool:
        raise ValueError('BOS async_prefetch.enabled must be bool')
    for key, default in [('lookahead_batches',128), ('ready_queue_batches',4),
                         ('max_pfs_streak',8), ('max_download_rounds',3)]:
        if type(options.get(key,default)) is not int or options.get(key,default) <= 0:
            raise ValueError(f'Invalid BOS async_prefetch.{key}')
    if float(options.get('retry_cooldown_seconds',2)) < 0:
        raise ValueError('Invalid BOS retry_cooldown_seconds')


class _BatchQueueDataset(torch.utils.data.IterableDataset):
    def __init__(self, data, jobs, collate):
        self.data, self.jobs, self.collate = _TaggedDataset(data), jobs, collate
        self.owner_pid = os.getpid()

    def __iter__(self):
        while True:
            try:
                request = self.jobs.get(timeout=1.)
            except queue.Empty:
                if os.getppid() != self.owner_pid:
                    # A worker started after parent death can mistake PID 1 for
                    # its owner in PyTorch's watchdog. Returning the iterable
                    # then leaves it polling the orphaned index queue forever.
                    if torch.utils.data.get_worker_info() is None:
                        raise PrefetchFailure('BOS batch queue lost its owner')
                    import psutil
                    try:
                        for child in reversed(psutil.Process().children(recursive=True)):
                            try: child.kill()
                            except psutil.NoSuchProcess: pass
                    finally:
                        os._exit(0)  # close inherited cache locks, no queue joins
                continue
            if request is None:
                return
            if isinstance(request, DeferredBosBatch):
                yield request.tag, None, {'category': 'bos_deferred', 'message': request.reason}
                continue
            raw = self.collate([self.data[item] for item in request])
            tag, batch, error = raw
            if error is not None:
                if (self.data.data.bos_config.get('async_prefetch',{}).get('ready_switch') and
                        error['category'] in ('invalid_input','corrupt','deadline','transient_io')):
                    error = dict(category='quarantine',message=error['category'])
                else:
                    error = dict(error, category='executor_bug')
            yield tag, batch, error


def _identity(value):
    return value


def _deprioritize_bos_decode(_worker_id):
    if os.name == 'posix':
        os.nice(5)


class BosNotReady(TimeoutError):
    """A bounded background-only poll has no decoded batch yet."""


class _ReleasedIterator:
    """Poll fatal status while preserving DataLoader's raw-worker close API."""
    def __init__(self, owner, raw):
        self.owner, self.raw = owner, raw
        self.completed = 0
        self.decode_wait_started = None

    def __getattr__(self, name):
        return getattr(self.raw,name)

    def __iter__(self):
        return self

    def __next__(self):
        start = time.monotonic()
        while True:
            self.owner._check_dispatcher()
            try: result = next(self.raw)
            except RuntimeError as exc:
                if 'DataLoader timed out' not in str(exc):
                    raise
                if getattr(self.owner, '_background_poll', False):
                    stats = self.owner._dispatcher.stats
                    submitted = sum(stats.get(key, 0) for key in ('bos_batches', 'pfs_batches', 'deferred_batches'))
                    if submitted <= self.completed:
                        self.decode_wait_started = None
                    elif self.decode_wait_started is None:
                        self.decode_wait_started = time.monotonic()
                    elif (time.monotonic()-self.decode_wait_started >
                          self.owner.training_cfg.get('dataloader_timeout_seconds', 180)):
                        raise PrefetchFailure('BOS decoder stalled after a ready batch was dispatched') from None
                    raise BosNotReady('Optional BOS not ready') from None
                if time.monotonic()-start > self.owner.training_cfg.get('dataloader_timeout_seconds',180):
                    # Fail closed instead of losing an unknown request.
                    raise PrefetchFailure('BOS/PFS ready queue deadline; resume from checkpoint') from None
                continue
            self.owner._check_dispatcher()
            self.completed += 1
            self.decode_wait_started = None
            tag,batch,error = result
            if error is not None and error.get('category') == 'bos_deferred':
                return tag, None, error
            self.owner._dispatcher.release(tag)
            if error is not None:
                if error['category']=='quarantine':return tag,None,error
                if self.owner._background_poll:
                    return tag, None, {'category': 'bos_deferred', 'message': 'cache-only decode failed'}
                # The fixed-quota stream must fail before advancing this tag.
                raise TaggedDataError(tag,dict(error,category='executor_bug'))
            return tag,batch,error


class BosReadyDataStream(ReadyDataStream):
    def __init__(self, data, sampler, training_cfg, logger, background_poll=False, **kwargs):
        self.switch = None
        self._background_poll = bool(background_poll)
        self.options = dict(data.bos_config.get('async_prefetch',{}))
        validate_options(self.options)
        if int(training_cfg.get('num_workers',4)) < 1:
            raise ValueError('BOS async_prefetch requires num_workers>=1')
        self._original_runtime = dict(data.bos_config)
        self._order_pool = self._order_future = None
        self._dispatcher = None
        self._cache = None
        try:
            super().__init__(data,sampler,training_cfg,logger,**kwargs)
        except Exception:
            self.close()
            raise

    def _start(self):
        self._advance_epoch()
        workers = int(self.training_cfg.get('num_workers',4))
        local_world = int(os.environ.get('LOCAL_WORLD_SIZE','1'))
        if local_world <= 0:
            raise ValueError('LOCAL_WORLD_SIZE must be positive')
        from data.sdk.resilient import _root
        # Keep the fixed-quota sampler, strict FIFO and cursor. Only share I/O.
        strict_node = self.options.get('fixed_quota_node_download', False)
        if strict_node:
            limit = self.options.get('download_concurrency_per_node')
            if (strict_node is not True or self._background_poll
                    or self.options.get('mode') != 'fixed_quota'
                    or self.options.get('node_shared_cache') is not True
                    or type(limit) is not int or not 1 <= limit <= 64):
                raise ValueError('Invalid fixed-quota node download configuration')
            self._original_runtime = dict(self._original_runtime, concurrency_per_node=limit)
        base = _root(self._original_runtime)
        node_service = (self._background_poll or strict_node) and self.options.get('node_shared_cache', True)
        budget = int(self._original_runtime.get('cache_bytes', 2*2**30))
        if node_service:
            from data.sdk.node_download import job_cache_root
            base = job_cache_root(base, budget, self._original_runtime['concurrency_per_node'])
        self._cache, self._cache_lock = new_cache(base,getattr(self.sampler,'rank',0))
        runtime = dict(self._original_runtime,cache_dir=str(self._cache),admission_dir=str(base),
                       cache_bytes=int(self._original_runtime.get('cache_bytes',2*2**30))//local_world,
                       cache_only=True)
        if node_service or self.options.get('node_shared_cache', False):
            runtime.update(node_cache_dir=str(base/'shared-v1'),
                           node_cache_bytes=int(self._original_runtime.get('cache_bytes',2*2**30)),
                           cache_bytes=int(self._original_runtime.get('cache_bytes',2*2**30)))
        if node_service:
            concurrency = runtime['concurrency_per_node']
            slots = (concurrency + local_world - 1) // local_world
            runtime.update(node_download_service=True, node_rank_soft_bytes=budget//local_world,
                           node_ledger_wait_seconds=.1, node_download_slots=slots)
        self.data.bos_config = runtime
        # Fork decoder workers BEFORE starting any dispatcher thread/download
        # process. Their workers only receive READY requests through this queue.
        ctx = mp.get_context('fork')
        self._jobs = ctx.Queue(self.options.get('ready_queue_batches',4))
        ds = _BatchQueueDataset(self.data,self._jobs,self._collate)
        self.loader = torch.utils.data.DataLoader(ds,batch_size=None,collate_fn=_identity,
            num_workers=workers,in_order=False,persistent_workers=False,
            prefetch_factor=int(self.training_cfg.get('dataloader_prefetch_factor',self.training_cfg.get('prefetch_factor',4))),
            timeout=1.,multiprocessing_context=ctx,
            worker_init_fn=_deprioritize_bos_decode if node_service else None)
        raw = iter(self.loader)
        self.iterator = raw
        if self._background_poll and raw._worker_pids_set:
            # PyTorch's process-wide SIGCHLD handler must not raise optional
            # worker failures on the training thread. Its iterator still
            # detects dead workers when polled by the BOS producer.
            from torch.utils.data._utils import signal_handling
            signal_handling._remove_worker_pids(id(raw))
            raw._worker_pids_set = False
        snapshot = ConsumptionCursor(self.cursor.epoch,len(self.sampler),self.cursor.frontier,
                                     [pair[:] for pair in self.cursor.ranges])
        from optimizations.pfs_start8 import front
        self.pfs_first=False
        requests = front(self,_TaggedSampler(self.sampler,snapshot))
        dispatch_options = dict(self.options, mode=self.options.get('mode', 'pfs_backed'),
                                defer_bad_blocks=self._background_poll)
        prefetcher = BlockPrefetcher(runtime, dispatch_options)
        if node_service and self._background_poll:
            dispatch_options['lookahead_batches'] = min(dispatch_options.get('lookahead_batches', 8), 8)
        self._epoch_plan = None
        if node_service and self._background_poll and hasattr(self.sampler, 'seed_for_epoch') and getattr(self.data, 'index_fingerprint', None):
            from optimizations.shared_bos_plan import SharedBosPlan
            columns = getattr(self.data.records, 'bos_plan_columns', lambda: None)()
            if columns is not None or self.sampler.tar_locality_order is None:
                self.sampler.node_plan = None
                self._epoch_plan = SharedBosPlan(self.sampler, base, self.signature, self.cursor.epoch,
                                                 columns or [], self.logger)
        self._dispatcher = ReadyDispatcher(
            requests, self.data.bos_prefetch_specs, self._jobs, prefetcher, dispatch_options, workers,
            prepare=self._epoch_plan.prepare if self._epoch_plan is not None else None,
        )
        self.iterator = _ReleasedIterator(self,raw)
        if self._dispatcher.decode_window:
            if not strict_node or self.cursor.ranges:
                raise ValueError("bounded FIFO requires a contiguous fixed-quota cursor")
            self._dispatcher.decode_cursor = self.cursor
        if self.options.get('pfs_backfill'):
            from data.sdk.pfs_backfill import BucketBackfill
            self._dispatcher.backfill = BucketBackfill(self)
        if self.options.get('ready_switch'):
            if (self._dispatcher.backfill is not None or not strict_node or
                    not self._dispatcher.decode_window or not 1000<=self.options['rescue_after_ms']<=30000):
                raise ValueError("PFS fallback requires bounded ordered backfill")
            self._dispatcher.publish_decode_end(self.cursor)
            self._dispatcher.rescue_seconds=self.options['rescue_after_ms']/1000
        self._dispatcher.start()
        self.logger.info('BOS async ready dispatch: epoch=%d lookahead=%d scheduler=%s cache_bytes=%d rank_download_slots=%d',
                         self.cursor.epoch, dispatch_options.get('lookahead_batches', 128),
                         'node' if node_service else 'rank', runtime['cache_bytes'], prefetcher.download_slots)

    def _check_dispatcher(self):
        if self.switch is not None and self.switch.stop.is_set():raise RuntimeError('receiver closed')
        if self._dispatcher.error is not None:
            raise self._dispatcher.error

    def state_dict(self, pending_batch=False, unconsumed_batches=()):
        state = super().state_dict(pending_batch, unconsumed_batches)
        if self.options.get('pfs_backfill') or self.options.get('ready_switch'):
            # The checkpoint represents complete permutation intervals only.
            pos = state['batch_offset']
            if (state['consumed_ranges'] or state['future_epochs'] or
                    (pos != len(self.sampler) and pos % self.training_cfg['checkpointing_steps'])):
                raise ValueError('cannot checkpoint within a backfill interval')
        return state

    def prepare_ordered(self):
        # Only move ready CPU data to the warm buffer. next_batch on the
        # training thread remains the sole owner of cursor advancement.
        if not self.options.get('ordered_lookahead') or self.cursor.frontier >= self.cursor.length:
            return
        if self._order_future is not None:
            raise RuntimeError('duplicate ordered prefetch')
        if self._order_pool is None:
            from concurrent.futures import ThreadPoolExecutor
            self._order_pool = ThreadPoolExecutor(1, thread_name_prefix='ordered-read')
        from runtime185 import ordered
        self._order_future = self._order_pool.submit(ordered, self)

    def next_batch(self):
        if self._order_future is not None:
            future, self._order_future = self._order_future, None
            future.result()
        if self.cursor.frontier == self.cursor.length:
            self.close()
            self._start()
        if self.options.get('ready_switch'):
            from optimizations.ready_switch185 import ReadySwitch
            if self.switch is None:self.switch=ReadySwitch(self)
            if not self._warm_buffer:self._warm_buffer.append(self.switch.select())
            batch=super().next_batch()
            if self.options.get('ready_tag_span'):
                self._dispatcher.publish_decode_end(self.cursor)
            return batch
        self._check_dispatcher()
        from runtime185 import ordered
        ordered(self)
        return super().next_batch()

    def wait_ready(self,min_batches,timeout_seconds):
        # Super uses queue.qsize and assumes one finite sampler iterator. This
        # stream instead checks actual completed payloads; no cursor advancement.
        capacity = int(self.training_cfg.get('num_workers',4))*int(self.training_cfg.get('dataloader_prefetch_factor',self.training_cfg.get('prefetch_factor',4)))
        if min_batches <= 0 or min_batches > capacity or timeout_seconds < 0:
            raise ValueError('Invalid BOS ready prefill target/deadline')
        remaining = len(self._tagged_sampler)
        target = min(min_batches,remaining)
        start = time.monotonic()
        def completed():
            if self.pfs_first:
                return sum(tag[1]<target for tag,batch,err in self._warm_buffer)
            return len(self._warm_buffer)
        while completed() < target and time.monotonic()-start < timeout_seconds:
            self._check_dispatcher()
            try: raw = next(self.iterator.raw)
            except RuntimeError as exc:
                if 'DataLoader timed out' in str(exc): continue
                raise
            tag,batch,error = raw
            self._dispatcher.release(tag)
            if error is not None and error.get('category')!='quarantine':
                raise TaggedDataError(tag,dict(error,category='executor_bug'))
            self._warm_buffer.append(raw)
        ready = completed()
        errors=sum(err is not None for tag,batch,err in self._warm_buffer if not self.pfs_first or tag[1]<target)
        return dict(ready=ready>=target,ready_batches=ready,valid_ready_batches=ready-errors,
                    error_batches=errors,buffered_batches=len(self._warm_buffer),target_batches=target,
                    elapsed_seconds=time.monotonic()-start,prefetch_capacity=capacity,exhausted=False)

    def metrics(self):
        if self._dispatcher is None:
            return {}
        values = dict(self._dispatcher.stats)
        values.update(self._dispatcher.prefetcher.stats)
        return {'data/bos_async_'+key+'_rank0':float(value) for key,value in values.items()}

    def close(self):
        if self.switch is not None:
            self.switch.close()
            self.switch=None
        if self._order_pool is not None:
            self._order_pool.shutdown(wait=True)
            self._order_pool = self._order_future = None
        dispatcher = self._dispatcher
        if dispatcher is not None:
            dispatcher.close()
            self.logger.info('BOS async dispatch statistics: %s; cache: %s',dict(dispatcher.stats),dict(dispatcher.prefetcher.stats))
        # Super needs the real iterator when assigning private shutdown fields.
        if isinstance(getattr(self, 'iterator', None),_ReleasedIterator):
            self.iterator = self.iterator.raw
        if hasattr(self, 'iterator'):
            super().close()
        if hasattr(self,'_jobs'):
            self._jobs.cancel_join_thread(); self._jobs.close()
            del self._jobs
        if self._cache is not None:
            remove_cache(self._cache,self._cache_lock)
            self._cache = None
        self.data.bos_config = self._original_runtime
        self._dispatcher = None
