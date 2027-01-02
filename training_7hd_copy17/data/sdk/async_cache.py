"""Bounded, killable background BOS prefetch. No training cursor lives here.

Each rank owns an ephemeral cache. Admission accounts for all READY/inflight
blocks; a block is removed only after all dispatched decodes referencing it
have returned. A checkpoint replay may download it again, never skip it.
"""
from collections import Counter
from dataclasses import dataclass
import subprocess
import sys
import json
import fcntl
import os
import shutil
import tempfile
import threading
from pathlib import Path
import queue
import random
import time

from .resilient import _event, adjacent_ranges, block_key, cache_range_spec, discard_reader, read_sample
from .bos import BosReadError


class PrefetchFailure(RuntimeError):
    category = 'executor_bug'


@dataclass(frozen=True)
class DeferredBosBatch:
    tag: tuple
    reason: str


def endpoint_failure(code, status):
    return (status in {401, 403, 408, 425, 429}
            or (isinstance(status, int) and 500 <= status < 600)
            or code in {'RetryBudgetExhausted', 'PrefetchDeadline', 'ConnectionError',
                        'TimeoutError', 'AccessDenied', 'FileNotFoundError'})


def _download_one(spec, deadline, *, cache=None, fetch=None):
    cfg = spec['runtime']
    try:
        if cache is None:
            read_sample(spec, deadline)
        else:
            cache.read_and_pin(spec, deadline, fetch=fetch)
        if not (Path(cfg['cache_dir']) / (block_key(spec) + '.block')).is_file():
            raise BosReadError('CachePublishFailed')
        return True, None, None
    except Exception as exc:
        # Never forward raw SDK exception strings/signatures.
        code = getattr(exc, 'code', type(exc).__name__)
        status = getattr(exc, 'status_code', None)
        # Reset connection pools for exhausted transient requests only in
        # the opted-in fixed-quota pipeline. Never substitute a different sample.
        opts = cfg.get('async_prefetch', {})
        reset = (opts.get('mode') == 'fixed_quota' and opts.get('fixed_quota_node_download') is True
                 and code in {'RetryBudgetExhausted', 'TimeoutError', 'ConnectionError'})
        if status in {401, 403} or reset:
            discard_reader(cfg)
        return False, code, status


def _range_fetch(cache, group):
    start = group[0]['block_offset']
    end = max(spec['block_offset'] + spec['block_size'] for spec in group)
    merged = dict(group[0], block_offset=start, block_size=end - start)
    blob = failure = None

    def fetch(spec, deadline):
        nonlocal blob, failure
        if blob is None and failure is None:
            try:
                blob = cache.fetch(merged, deadline)
                _event(cache.base, 'coalesced_get', images=len(group), bytes=len(blob),
                       image_bytes=sum(item['block_size'] for item in group))
            except Exception as exc:
                failure = exc
        if failure is not None:
            if getattr(failure, 'status_code', None) == 416:
                # Identify the invalid range individually so its neighbors can train.
                return cache.fetch(spec, deadline)
            raise failure
        offset = spec['block_offset'] - start
        return blob[offset:offset + spec['block_size']]

    return fetch


def _download_adjacent(specs, deadline):
    from .node_cache import NodeCache

    cache = NodeCache(specs[0]['runtime'])
    # Holes left by existing pins can split a span. Do not fetch cached bytes
    # just because their mailboxes arrived with otherwise adjacent requests.
    missing = [spec for spec in specs if not (cache.root / (block_key(spec) + '.block')).is_file()]
    fetches = {}
    for group in adjacent_ranges(missing):
        if len(group) > 1:
            fetch = _range_fetch(cache, group)
            fetches.update((block_key(spec), fetch) for spec in group)
    return [_download_one(spec, deadline, cache=cache, fetch=fetches.get(block_key(spec))) for spec in specs]


def _download_worker(commands, results):
    while True:
        command = commands.get()
        if command is None:
            return
        group = command.get('coalesced')
        cfg = command['runtime']
        now = time.monotonic()
        deadline = now + cfg.get('sample_deadline_seconds', 45)
        if group is None:
            results.put(_download_one(command, deadline))
        else:
            deadline = min(deadline, now + cfg.get('retry_budget_seconds', 40))
            results.put({'outcomes': _download_adjacent(group, deadline)})


class _PipeCommands:
    def __init__(self,stream):self.stream=stream
    def put_nowait(self,spec):
        self.stream.write((json.dumps(spec)+'\n').encode());self.stream.flush()


class _PipeResults:
    def __init__(self,stream):
        self.ready = False
        self.stream=stream;self.buffer=b''
        os.set_blocking(stream.fileno(),False)
    def get_nowait(self):
        try:
            data=os.read(self.stream.fileno(),65536)
            self.buffer+=data
        except BlockingIOError:pass
        while b'\n' in self.buffer:
            line,self.buffer=self.buffer.split(b'\n',1)
            if line == b'BOS_PREFETCH_READY':
                self.ready = True
                continue
            if line.startswith(b'BOS_PREFETCH_RESULT '):
                return json.loads(line[len(b'BOS_PREFETCH_RESULT '):])
        if len(self.buffer)>65536:raise PrefetchFailure('Invalid BOS worker result protocol')
        raise queue.Empty


class DownloadProcess:
    def __init__(self, worker_target=_download_worker):
        self.worker_target = worker_target
        self.process = None

    def _spawn(self):
        # multiprocessing.spawn reimports training __main__ (Torch/model stack)
        # on every rank. A small SDK-only subprocess avoids that PFS/startup load.
        module=self.worker_target.__module__
        if module in ('__main__','__mp_main__'):
            raise PrefetchFailure('BOS worker target must have an importable module name')
        target=module+':'+self.worker_target.__name__
        env=dict(os.environ)
        # The pod's usercustomize imports Torch over PFS. Keep fault tolerance
        # in the trainer and pass its import paths explicitly to SDK children.
        env['PYTHONNOUSERSITE'] = '1'
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        root=str(Path(__file__).resolve().parents[2])
        env['PYTHONPATH']=os.pathsep.join(dict.fromkeys([root,*map(str,sys.path)]))
        self.process=subprocess.Popen([sys.executable,'-m','data.sdk.async_download_worker',target],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,env=env)
        self.commands=_PipeCommands(self.process.stdin)
        self.results=_PipeResults(self.process.stdout)

    def close(self):
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=5)
        for path in getattr(self, 'staged_blocks', ()):
            path.unlink(missing_ok=True)
        self.process.stdin.close();self.process.stdout.close()
        self.process=None

    def submit(self, spec):
        self._submit(spec, [spec])

    def submit_group(self, group):
        self._submit({'runtime': group[0]['runtime'], 'coalesced': group}, group)

    def _submit(self, command, specs):
        if self.process is None:
            self._spawn()
        shared = command['runtime'].get('node_cache_dir')
        self.staged_blocks = [Path(shared) / f'{block_key(spec)}.tmp-{self.process.pid}'
                              for spec in specs] if shared else []
        self.commands.put_nowait(command)
        self.deadline = time.monotonic() + float(command['runtime'].get('sample_deadline_seconds', 45))

    def poll(self):
        try:
            return self.results.get_nowait()
        except queue.Empty:
            exited = self.process.poll()
            if exited is None and time.monotonic() < self.deadline:
                raise
            self.close()
            return False, ('PrefetchDeadline' if exited is None else f'PrefetchWorkerExit{exited}'), None


class BlockPrefetcher:
    def __init__(self, runtime, options, worker_target=_download_worker):
        self.runtime = {k:v for k,v in runtime.items() if k != 'sources'}
        self.options = options
        self.root = Path(runtime['cache_dir'])
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.limit = int(runtime['cache_bytes'])
        self.node_cache = None
        if runtime.get('node_cache_dir'):
            from .node_cache import NodeCache
            self.node_cache = NodeCache(runtime)
        self.blocks = {}  # key -> spec, refs, ready, attempts, not_before
        self.requests = {}  # original (epoch, batch) -> referenced block keys
        self.inflight = {}  # slot -> requested cache block
        self.node_download = bool(runtime.get('node_download_service'))
        self.download_slots = int(runtime.get('node_download_slots', 1)) if self.node_download else 1
        if self.node_download:
            from .node_download import NodeDownloadClient
            self.download = NodeDownloadClient(self.root, runtime['concurrency_per_node'])
        else:
            self.download = DownloadProcess(worker_target)
        self.closed = False
        self.last_failure = None
        self.stats = Counter()

    @property
    def active(self):
        return next(iter(self.inflight.copy().values()), None)

    def admit(self, tag, specs):
        if tag in self.requests:
            return True
        ranges = (cache_range_spec(spec, self.runtime) for spec in specs)
        unique = {block_key(spec): spec for spec in ranges}
        # Admit whole batches, never accumulate partial batches that deadlock
        # while all memory is pinned and no complete batch can be decoded.
        required = sum(spec['block_size'] for spec in unique.values())
        if required > self.limit:
            raise PrefetchFailure(f'One BOS batch needs {required} cache bytes; rank budget is {self.limit}')
        extra = sum(spec['block_size'] for key, spec in unique.items() if key not in self.blocks)
        used = sum(row['spec']['block_size'] for row in self.blocks.values())
        fair_share = self.runtime.get('node_rank_soft_bytes', self.limit)
        if used+extra > self.limit or (self.requests and extra and used+extra > fair_share):
            return False
        if self.node_cache is not None:
            try:
                if not self.node_cache.reserve(self.root,{k:s['block_size'] for k,s in unique.items()}):
                    return False
            except TimeoutError:
                if not self.runtime.get('node_download_service'):
                    raise
                self.stats['admission_busy'] += 1
                return False
        self.requests[tag] = tuple(unique)
        for key, spec in unique.items():
            if key not in self.blocks:
                spec = dict(spec, runtime=dict(self.runtime, cache_only=False))
                self.blocks[key] = dict(spec=spec, refs=0, ready=False, attempts=0, not_before=0.)
            self.blocks[key]['refs'] += 1
        self.stats['peak_reserved_bytes'] = max(self.stats['peak_reserved_bytes'], used+extra)
        return True

    def ready(self, tag):
        return tag in self.requests and all(self.blocks[k]['ready'] for k in self.requests[tag])

    def failure(self, tag):
        return next((self.blocks[k]['failure'] for k in self.requests.get(tag, ())
                     if 'failure' in self.blocks[k]), None)

    def release(self, tag, discard=False):
        keys = self.requests.get(tag, ())
        last = [key for key in keys if self.blocks[key]['refs'] == 1]
        if discard:
            for slot, key in list(self.inflight.items()):
                if key in last:
                    if self.node_download:
                        self.download.cancel(slot)
                    else:
                        self.download.close()
                    del self.inflight[slot]
        for key in last:
            if not discard and (not self.blocks[key]['ready'] or key in self.inflight.values()):
                raise PrefetchFailure('Cannot release an unfinished BOS block')
        # Preserve the complete request if the node ledger is busy.
        if last and self.node_cache is not None:
            self.node_cache.release(self.root, last)
        self.requests.pop(tag, None)
        for key in keys:
            self.blocks[key]['refs'] -= 1
        for key in last:
            if self.node_cache is None:
                (self.root/(key+'.block')).unlink(missing_ok=True)
            del self.blocks[key]
            self.stats['evicted_blocks'] += 1

    def _finish_download(self, row, outcome, now):
        ok, code, status = outcome
        if ok:
            row['ready'] = True
            self.last_failure = None
            self.stats['downloaded_blocks'] += 1
            self.stats['completed_block_bytes'] += row['spec']['block_size']
            return
        optional = self.options.get('mode') == 'pfs_backed'
        self.last_failure = f'code={code}, status={status}'
        if self.options.get('defer_bad_blocks') and (status in {404, 410, 416} or code in {
                'ImageHashMismatch', 'ShortBlockRange', 'RangeLengthMismatch'}):
            row['failure'] = self.last_failure
            self.stats['deferred_blocks'] += 1
            return
        transient = (code in {'RetryBudgetExhausted', 'PrefetchDeadline', 'CachePublishFailed', 'TimeoutError'}
                     or status in {408, 429, 500, 502, 503, 504})
        strict_node = self.options.get('mode') == 'fixed_quota' and self.options.get('fixed_quota_node_download') is True
        if strict_node and status is None and code in {'ConnectionError', 'ConnectTimeout', 'ReadTimeout'}:
            transient = True
        if (optional or strict_node) and isinstance(code, str) and code.startswith('PrefetchWorkerExit'):
            transient = True
        if self.options.get('defer_bad_blocks') and endpoint_failure(code, status):
            transient = True
        exhausted = row['attempts'] >= int(self.options.get('max_download_rounds', 3))
        # One bounded 512px-style recovery cycle for a transient on the
        # fixed plan. Keep the exact request, deadlines, and byte reservation.
        recover = (strict_node and transient and exhausted and (self.options.get('pfs_backfill') or self.options.get('ready_switch'))
                   and row.get('recoveries',0) < self.options.get('transient_cooldown_cycles',0))
        if recover:
            row['recoveries'] = row.get('recoveries',0) + 1
        if status in (401,403) or code in ("AccessDenied","InvalidAccessKeyId","SignatureDoesNotMatch"):
            raise PrefetchFailure('BOS access denied; quota retained')
        if strict_node and self.options.get('rescue_after_ms') and (
                status in (404,410) or (transient and exhausted and not recover)):
            row['failure']='missing' if status in (404,410) else 'timeout'
            self.stats['deferred_blocks']+=1
            return
        if not transient or (exhausted and not optional and not recover):
            raise PrefetchFailure(f'BOS background download failed: code={code}, status={status}; quota retained')
        cooldown = float(self.options.get('retry_cooldown_seconds', 2))
        if exhausted:
            # Keep optional requests and their reservations during a brief
            # endpoint outage. PFS can run independently of the cooldown.
            cooldown = max(30., cooldown)
            row['attempts'] = 0
            self.stats['cooldown_rounds'] += 1
        if strict_node:
            # Local randomness only. Do not consume the training RNG.
            cooldown += random.SystemRandom().uniform(0., cooldown * .25)
        elif optional:
            cooldown += random.uniform(0., cooldown * .25)
        row['not_before'] = now + cooldown
        self.stats['retry_rounds'] += 1
        from .resilient import _event
        _event(self.root, 'prefetch_retry', code=code, status=status,
               cooldown_seconds=cooldown, exhausted=exhausted)

    def poll(self):
        now = time.monotonic()
        for slot, key in list(self.inflight.items()):
            try:
                outcome = self.download.poll(slot=slot) if self.node_download else self.download.poll()
            except queue.Empty:
                continue
            del self.inflight[slot]
            self._finish_download(self.blocks[key], outcome, now)
        busy = set(self.inflight.values())
        candidates = ((key, row) for key, row in self.blocks.items()
                      if key not in busy and not row['ready'] and 'failure' not in row and row['not_before'] <= now)
        slots = (slot for slot in range(self.download_slots) if slot not in self.inflight)
        for slot, (key, row) in zip(slots, candidates):
            if self.node_download:
                self.download.submit(row['spec'], slot=slot)
            else:
                self.download.submit(row['spec'])
            row['attempts'] += 1
            self.inflight[slot] = key
        self.stats['peak_download_inflight'] = max(self.stats['peak_download_inflight'], len(self.inflight))

    def close(self):
        self.closed = True
        self.download.close()


class ReadyDispatcher:
    """Single producer owns the prefetch ledger; main thread only releases tags."""
    def __init__(self, requests, specs_fn, jobs, prefetcher, options, workers, prepare=None):
        self.requests, self.specs_fn, self.jobs = iter(requests), specs_fn, jobs
        self.prefetcher, self.options, self.workers = prefetcher, options, workers
        self.prepare = prepare
        self.backfill = None
        self.rescue_seconds = None
        self.rescue_head = None
        # Single writer ReadySwitch publishes a tag only after MIN confirms
        # no common decoded batch. No cursor or reservation ownership transfer.
        self.blocked_frontier = None
        self.discards = set()
        self.decode_cursor = None
        self.decode_end = None
        self.dual=None
        if 'split_ready_batches' in options:
            from data.sdk.split_ready14 import Credits
            self.dual=Credits(options)
        self.decode_window = options.get('decode_window', 0)
        if type(self.decode_window) is not int or not (0 <= self.decode_window <= 7 or
                (self.decode_window==24 and options.get("ready_switch") and
                 options.get("decoded_queue_batches")==24 and (self.dual or (options.get("ready_tag_span")==64 and options.get("lookahead_batches")==64)))):
            raise ValueError("decode_window must fit the bounded ordered buffer")
        self.stop = threading.Event()
        self.releases = queue.Queue()
        self.error = None
        self.stats = Counter()
        self._release_pending = None
        self.thread = threading.Thread(target=self._run, name='bos-ready-dispatch', daemon=True)

    def start(self):
        self.thread.start()

    def release(self, tag):
        self.releases.put(tuple(tag))

    def _run(self):
        try:
            if getattr(self.prefetcher, 'runtime', {}).get('node_download_service') and sys.platform == 'linux':
                # Linux niceness is per thread. Planning must yield CPU to the
                # training thread and to the PFS worker processes.
                tid = threading.get_native_id()
                try:
                    if os.getpriority(os.PRIO_PROCESS, tid) < 10:
                        os.setpriority(os.PRIO_PROCESS, tid, 10)
                except OSError:
                    # Container niceness restrictions are advisory for BOS.
                    pass
            if self.prepare is not None:
                self.prepare(self.stop)
            self._dispatch()
        except Exception as exc:
            self.error = exc if isinstance(exc, PrefetchFailure) else PrefetchFailure(
                f'BOS dispatcher failed ({type(exc).__name__}); no requests discarded')
        finally:
            self.prefetcher.close()

    def _drain_releases(self):
        while True:
            if self._release_pending is None:
                try:
                    self._release_pending = self.releases.get_nowait()
                except queue.Empty:
                    return
            try:
                if self._release_pending in self.discards:
                    self.prefetcher.release(self._release_pending,discard=True)
                    self.discards.remove(self._release_pending)
                else:
                    self.prefetcher.release(self._release_pending)
            except TimeoutError:
                if not getattr(self.prefetcher, 'runtime', {}).get('node_download_service'):
                    raise
                self.stats['release_busy'] += 1
                return
            self._release_pending = None

    def _rescue(self,pending):
        # Allow reordering first. Only replace missing rows at a blocked frontier.
        if not self.rescue_seconds or not pending:
            return None
        tag,request,specs=pending[0]
        if not specs or tag[1]>self.decode_cursor.frontier+1:
            return None
        pre=self.prefetcher
        now=time.monotonic()
        if self.rescue_head!=tag:
            self.rescue_head=tag
            self.since=now
        failed=pre.failure(tag)
        if not failed:
            # FAST32: the split selector has already waited for a global
            # no-common vote and the grace interval. Keep other modes unchanged.
            if self.dual:
                if self.blocked_frontier != tag:
                    return None
            elif now-self.since < self.rescue_seconds:
                return None
        output=[]
        for epoch,offset,idx in request:
            spec=self.specs_fn([idx])
            if spec:
                key=block_key(cache_range_spec(spec[0],pre.runtime))
                row=pre.blocks.get(key,{})
                if key not in pre.requests.get(tag,()) or not row.get('ready'):
                    idx=('reserve185',idx,row.get('failure','late'))
            output.append((epoch,offset,idx))
        # Recheck after metadata lookup, which can release the GIL.
        if not failed and self.dual and self.blocked_frontier != tag:
            return None
        return output

    def publish_decode_end(self, cursor):
        # The consumer is the only writer. Count delivered updates, not the
        # oldest unresolved tag. Publish one immutable bound for the I/O thread.
        span = self.options.get('ready_tag_span', self.decode_window)
        if not self.decode_window <= span <= self.options.get('lookahead_batches',32):
            raise ValueError("invalid decode window or tag span")
        if getattr(self,'dual',None) is not None:
            self.decode_end=min(cursor.length,cursor.frontier+span)
            return
        count = cursor.frontier + sum(b-a for a,b in cursor.ranges)
        self.decode_end = min(cursor.length, count+self.decode_window, cursor.frontier+span)

    def _dispatch(self):
        pending = []
        exhausted = False
        streak = 0
        window = self.options.get('lookahead_batches',128)
        while not self.stop.is_set():
            self._drain_releases()
            while not exhausted and len(pending) < window:
                try: request = self.backfill.pull(self.requests) if self.backfill else next(self.requests)
                except StopIteration:
                    exhausted = True
                    break
                tag = tuple(request[0][:2])
                specs = self.specs_fn([item[2] for item in request])
                if self.dual:self.dual.plan(tag,request,self.specs_fn.__self__)
                pending.append((tag,request,specs))
                self.stats['planned_batches'] += 1
            self.prefetcher.poll()
            if self.backfill:
                self.backfill.reap(self.prefetcher, pending)
            self.stats['pending_batches'] = len(pending)
            self.stats['reserved_bytes'] = sum(row['spec']['block_size'] for row in self.prefetcher.blocks.values())
            self.stats['ready_blocks'] = sum(row['ready'] for row in self.prefetcher.blocks.values())
            io_pending=pending[:self.options['bos_io_window']] if self.dual else pending
            for tag, _, specs in io_pending:
                if specs:
                    admitted = self.prefetcher.admit(tag,specs)
                    if not admitted and getattr(self.prefetcher, 'node_cache', None) is not None:break
            if self.options.get('defer_bad_blocks'):
                pending = self._defer_failed(pending)
            if self.backfill and pending and pending[0][2] and not self.prefetcher.ready(pending[0][0]):
                self.backfill.try_swap(self, pending)
            if self.dual:
                # Split credits own candidate selection. Only the head can
                # trigger recovery. No need to scan both lanes twice.
                recovery=None
                if pending and pending[0][2] and not self.prefetcher.ready(pending[0][0]):
                    recovery=self._rescue(pending)
                chosen=self.dual.choose(pending,self.prefetcher.ready,self.decode_end,recovery)
                if chosen!=0:recovery=None
            else:
                pfs = next((i for i,(_,_,specs) in enumerate(pending) if not specs),None)
                bos = next((i for i,(tag,_,specs) in enumerate(pending) if specs and self.prefetcher.ready(tag)),None)
                # Still prefetch future BOS images, but hand requests to decoders in plan order.
                chosen = 0 if pfs == 0 or bos == 0 else None
                recovery=self._rescue(pending) if chosen is None else None
                if recovery is not None:chosen=0
                if chosen is None and self.options.get('ready_switch'):
                    # Dispatch the original request with its own tag. Never retag a row.
                    chosen=min((i for i in (pfs,bos) if i is not None),default=None)
            if chosen is not None:
                tag,request,specs = pending[chosen]
                if recovery is not None:request=recovery
                # Limit by training consumption. Decoder completion and cache
                # eviction must NOT reopen slots while an earlier tag is slow.
                if self.decode_window:
                    if self.decode_cursor is None or tag[0] != self.decode_cursor.epoch:
                        raise PrefetchFailure("missing or stale decode cursor")
                    edge = self.decode_end
                    if edge is None:
                        edge = self.decode_cursor.frontier + self.decode_window
                    if tag[1] >= edge:
                        self.stats['decode_backpressure'] += 1
                        self.stop.wait(.005)
                        continue
                if self.dual:self.dual.issue(tag)
                try: self.jobs.put(request,timeout=.02)
                except queue.Full:
                    if self.dual:self.dual.cancel(tag)
                    continue
                if self.dual:del self.dual.planned[tag]
                if recovery is not None:
                    self.discards.add(tag)
                    self.stats['rescue_batches']+=1
                pending.pop(chosen)
                streak = 0 if specs else streak+1
                self.stats['bos_batches' if specs else 'pfs_batches'] += 1
                continue
            if exhausted and not pending:
                # Sentinels follow all jobs. Keep cache pins alive until results
                # return; shutdown/restart can always reconstruct from the cursor.
                for _ in range(self.workers):
                    while not self.stop.is_set():
                        try: self.jobs.put(None,timeout=.05); break
                        except queue.Full: self._drain_releases()
                while not self.stop.wait(.01):
                    self._drain_releases()
                return
            self.stats['not_ready_polls'] += 1
            self.stop.wait(.01)

    def _defer_failed(self, pending):
        remaining = []
        for tag, request, specs in pending:
            failure = self.prefetcher.failure(tag)
            if failure is None:
                remaining.append((tag, request, specs))
                continue
            try:
                self.prefetcher.release(tag, discard=True)
            except TimeoutError:
                # Preserve the reservation and its failure marker until the
                # node ledger becomes available.
                remaining.append((tag, request, specs))
                continue
            # Once released, keep this notification pending until the decoder
            # inbox has room. It advances only the producer's private cursor.
            while not self.stop.is_set():
                try:
                    self.jobs.put(DeferredBosBatch(tag, failure), timeout=.02)
                    self.stats['deferred_batches'] += 1
                    break
                except queue.Full:
                    self._drain_releases()
        return remaining

    def close(self):
        self.stop.set()
        if self.thread.ident is None:
            self.prefetcher.close()
            return
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            raise PrefetchFailure('BOS dispatcher did not stop')




def new_cache(base, rank):
    """Reap only unlocked caches owned by this feature, never active readers."""
    from .resilient import _lease
    with _lease(base,'async-init',1,time.monotonic()+10):
        for path in base.glob('async-rank*'):
            fd = None
            try:
                if path.is_symlink() or not path.is_dir() or path.stat().st_uid != os.getuid():
                    continue
                marker = path/'owner.lock'
                if not marker.is_file() or marker.is_symlink():
                    continue
                fd = os.open(marker,os.O_RDWR)
                try: fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError: continue
                shutil.rmtree(path)
            except FileNotFoundError:
                pass  # another live owner may finish cleanup concurrently
            finally:
                if fd is not None: os.close(fd)
        path = Path(tempfile.mkdtemp(prefix=f'async-rank{rank}-',dir=base))
        fd = os.open(path/'owner.lock',os.O_CREAT|os.O_RDWR,0o600)
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return path,fd


def remove_cache(path,fd):
    try: shutil.rmtree(path)
    finally: os.close(fd)
