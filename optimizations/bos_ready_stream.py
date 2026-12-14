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
                # No dropped/quota-replacing batches, including PFS decode errors.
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
                if self.owner._background_poll:
                    return tag, None, {'category': 'bos_deferred', 'message': 'cache-only decode failed'}
                # The fixed-quota stream must fail before advancing this tag.
                raise TaggedDataError(tag,dict(error,category='executor_bug'))
            return tag,batch,error


class BosReadyDataStream(ReadyDataStream):
    def __init__(self, data, sampler, training_cfg, logger, background_poll=False, **kwargs):
        self._background_poll = bool(background_poll)
        self.options = dict(data.bos_config.get('async_prefetch',{}))
        validate_options(self.options)
        if int(training_cfg.get('num_workers',4)) < 1:
            raise ValueError('BOS async_prefetch requires num_workers>=1')
        self._original_runtime = dict(data.bos_config)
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
        base = _root(self._original_runtime)
        node_service = self._background_poll and self.options.get('node_shared_cache', True)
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
        requests = _TaggedSampler(self.sampler,snapshot)
        dispatch_options = dict(self.options, mode=self.options.get('mode', 'pfs_backed'),
                                defer_bad_blocks=self._background_poll)
        prefetcher = BlockPrefetcher(runtime, dispatch_options)
        if node_service:
            dispatch_options['lookahead_batches'] = min(dispatch_options.get('lookahead_batches', 8), 8)
        self._epoch_plan = None
        if node_service and hasattr(self.sampler, 'seed_for_epoch') and getattr(self.data, 'index_fingerprint', None):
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
        self._dispatcher.start()
        self.logger.info('BOS async ready dispatch: epoch=%d lookahead=%d scheduler=%s cache_bytes=%d rank_download_slots=%d',
                         self.cursor.epoch, dispatch_options.get('lookahead_batches', 128),
                         'node' if node_service else 'rank', runtime['cache_bytes'], prefetcher.download_slots)

    def _check_dispatcher(self):
        if self._dispatcher.error is not None:
            raise self._dispatcher.error

    def next_batch(self):
        if self.cursor.frontier == self.cursor.length:
            self.close()
            self._start()
        self._check_dispatcher()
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
        while len(self._warm_buffer) < target and time.monotonic()-start < timeout_seconds:
            self._check_dispatcher()
            try: raw = next(self.iterator.raw)
            except RuntimeError as exc:
                if 'DataLoader timed out' in str(exc): continue
                raise
            tag,batch,error = raw
            self._dispatcher.release(tag)
            if error is not None:
                raise TaggedDataError(tag,dict(error,category='executor_bug'))
            self._warm_buffer.append(raw)
        ready = len(self._warm_buffer)
        return dict(ready=ready>=target,ready_batches=ready,valid_ready_batches=ready,
                    error_batches=0,buffered_batches=ready,target_batches=target,
                    elapsed_seconds=time.monotonic()-start,prefetch_capacity=capacity,exhausted=False)

    def metrics(self):
        if self._dispatcher is None:
            return {}
        values = dict(self._dispatcher.stats)
        values.update(self._dispatcher.prefetcher.stats)
        return {'data/bos_async_'+key+'_rank0':float(value) for key,value in values.items()}

    def close(self):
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
