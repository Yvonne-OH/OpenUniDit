"""Bounded, killable background BOS prefetch. No training cursor lives here.

Each rank owns an ephemeral cache. Admission accounts for all READY/inflight
blocks; a block is removed only after all dispatched decodes referencing it
have returned. A checkpoint replay may download it again, never skip it.
"""
from collections import Counter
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
import time

from .resilient import block_key, read_sample
from .bos import BosReadError


class PrefetchFailure(RuntimeError):
    category = 'executor_bug'


def _download_worker(commands, results):
    while True:
        spec = commands.get()
        if spec is None:
            return
        try:
            read_sample(spec, time.monotonic()+spec['runtime'].get('sample_deadline_seconds', 45))
            if not (Path(spec['runtime']['cache_dir'])/(block_key(spec)+'.block')).is_file():
                raise BosReadError('CachePublishFailed')
            results.put((True, None, None))
        except Exception as exc:
            # Never forward raw SDK exception strings/signatures.
            results.put((False, getattr(exc, 'code', type(exc).__name__), getattr(exc, 'status_code', None)))


class _PipeCommands:
    def __init__(self,stream):self.stream=stream
    def put_nowait(self,spec):
        self.stream.write((json.dumps(spec)+'\n').encode());self.stream.flush()


class _PipeResults:
    def __init__(self,stream):
        self.stream=stream;self.buffer=b''
        os.set_blocking(stream.fileno(),False)
    def get_nowait(self):
        try:
            data=os.read(self.stream.fileno(),65536)
            self.buffer+=data
        except BlockingIOError:pass
        while b'\n' in self.buffer:
            line,self.buffer=self.buffer.split(b'\n',1)
            if line.startswith(b'BOS_PREFETCH_RESULT '):
                return json.loads(line[len(b'BOS_PREFETCH_RESULT '):])
        if len(self.buffer)>65536:raise PrefetchFailure('Invalid BOS worker result protocol')
        raise queue.Empty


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
        self.active = None
        self.worker_target = worker_target
        self.process = None
        self.closed = False
        self.stats = Counter()

    def _spawn(self):
        # multiprocessing.spawn reimports training __main__ (Torch/model stack)
        # on every rank. A small SDK-only subprocess avoids that PFS/startup load.
        module=self.worker_target.__module__
        if module in ('__main__','__mp_main__'):
            raise PrefetchFailure('BOS worker target must have an importable module name')
        target=module+':'+self.worker_target.__name__
        env=dict(os.environ)
        root=str(Path(__file__).resolve().parents[2])
        env['PYTHONPATH']=os.pathsep.join(dict.fromkeys([root,*map(str,sys.path)]))
        self.process=subprocess.Popen([sys.executable,'-m','data.sdk.async_download_worker',target],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,env=env)
        self.commands=_PipeCommands(self.process.stdin)
        self.results=_PipeResults(self.process.stdout)

    def _stop_worker(self):
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=5)
        self.process.stdin.close();self.process.stdout.close()
        self.process=None

    def admit(self, tag, specs):
        if tag in self.requests:
            return True
        unique = {block_key(spec): spec for spec in specs}
        # Admit whole batches, never accumulate partial batches that deadlock
        # while all memory is pinned and no complete batch can be decoded.
        required = sum(spec['block_size'] for spec in unique.values())
        if required > self.limit:
            raise PrefetchFailure(f'One BOS batch needs {required} cache bytes; rank budget is {self.limit}')
        extra = sum(spec['block_size'] for key, spec in unique.items() if key not in self.blocks)
        used = sum(row['spec']['block_size'] for row in self.blocks.values())
        if used+extra > self.limit:
            return False
        if self.node_cache is not None:
            if not self.node_cache.reserve(self.root,{k:s['block_size'] for k,s in unique.items()}):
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

    def release(self, tag):
        for key in self.requests.pop(tag, ()):
            row = self.blocks[key]
            row['refs'] -= 1
            if row['refs'] == 0:
                if not row['ready'] or self.active == key:
                    raise PrefetchFailure('Cannot release an unfinished BOS block')
                if self.node_cache is not None:self.node_cache.release(self.root,[key])
                else:(self.root/(key+'.block')).unlink(missing_ok=True)
                del self.blocks[key]
                self.stats['evicted_blocks'] += 1

    def poll(self):
        now = time.monotonic()
        if self.active is not None:
            row = self.blocks[self.active]
            try:
                ok, code, status = self.results.get_nowait()
            except queue.Empty:
                timeout = float(self.runtime.get('sample_deadline_seconds', 45))
                if self.process.poll() is None and now-self.started < timeout:
                    return
                exited = self.process.poll()
                self._stop_worker()
                ok, code, status = False, ('PrefetchDeadline' if exited is None else f'PrefetchWorkerExit{exited}'), None
            if ok:
                row['ready'] = True
                self.stats['downloaded_blocks'] += 1
                self.stats['completed_block_bytes'] += row['spec']['block_size']
            else:
                transient = code in {'RetryBudgetExhausted', 'PrefetchDeadline', 'CachePublishFailed', 'TimeoutError'} or status in {408,429,500,502,503,504}
                exhausted = row['attempts'] >= int(self.options.get('max_download_rounds', 3))
                optional = self.options.get('mode') == 'pfs_backed'
                if not transient or (exhausted and not optional):
                    raise PrefetchFailure(f'BOS background download failed: code={code}, status={status}; quota retained')
                cooldown = float(self.options.get('retry_cooldown_seconds', 2))
                if exhausted:
                    # Optional BOS must not be permanently disabled by a busy
                    # node admission semaphore or a temporary network outage.
                    # Retain the request and cache reservation; PFS keeps running.
                    cooldown = max(30., cooldown)
                    row['attempts'] = 0
                    self.stats['cooldown_rounds'] += 1
                row['not_before'] = now+cooldown
                self.stats['retry_rounds'] += 1
                from .resilient import _event
                _event(self.root, 'prefetch_retry', code=code, status=status,
                       cooldown_seconds=cooldown, exhausted=exhausted)
            self.active = None
        for key, row in self.blocks.items():
            if not row['ready'] and row['not_before'] <= now:
                if self.process is None:
                    self._spawn()
                row['attempts'] += 1
                self.commands.put_nowait(row['spec'])
                self.active, self.started = key, time.monotonic()
                break

    def close(self):
        self.closed = True
        self._stop_worker()


class ReadyDispatcher:
    """Single producer owns the prefetch ledger; main thread only releases tags."""
    def __init__(self, requests, specs_fn, jobs, prefetcher, options, workers):
        self.requests, self.specs_fn, self.jobs = iter(requests), specs_fn, jobs
        self.prefetcher, self.options, self.workers = prefetcher, options, workers
        self.stop = threading.Event()
        self.releases = queue.Queue()
        self.error = None
        self.stats = Counter()
        self.thread = threading.Thread(target=self._run, name='bos-ready-dispatch', daemon=True)

    def start(self):
        self.thread.start()

    def release(self, tag):
        self.releases.put(tuple(tag))

    def _run(self):
        try:
            self._dispatch()
        except Exception as exc:
            self.error = exc if isinstance(exc, PrefetchFailure) else PrefetchFailure(
                f'BOS dispatcher failed ({type(exc).__name__}); no requests discarded')
        finally:
            self.prefetcher.close()

    def _drain_releases(self):
        while True:
            try: tag = self.releases.get_nowait()
            except queue.Empty: break
            self.prefetcher.release(tag)

    def _dispatch(self):
        pending = []
        exhausted = False
        streak = 0
        window = self.options.get('lookahead_batches',128)
        while not self.stop.is_set():
            self._drain_releases()
            while not exhausted and len(pending) < window:
                try: request = next(self.requests)
                except StopIteration:
                    exhausted = True
                    break
                tag = tuple(request[0][:2])
                specs = self.specs_fn([item[2] for item in request])
                pending.append((tag,request,specs))
                self.stats['planned_batches'] += 1
            self.prefetcher.poll()
            self.stats['pending_batches'] = len(pending)
            self.stats['reserved_bytes'] = sum(row['spec']['block_size'] for row in self.prefetcher.blocks.values())
            self.stats['ready_blocks'] = sum(row['ready'] for row in self.prefetcher.blocks.values())
            for tag, _, specs in pending:
                if specs:
                    admitted = self.prefetcher.admit(tag,specs)
                    if not admitted and self.prefetcher.node_cache is not None:break
            pfs = next((i for i,(_,_,specs) in enumerate(pending) if not specs),None)
            bos = next((i for i,(tag,_,specs) in enumerate(pending) if specs and self.prefetcher.ready(tag)),None)
            chosen = bos if bos is not None and (pfs is None or streak >= self.options.get('max_pfs_streak',8)) else pfs
            if chosen is not None:
                tag,request,specs = pending[chosen]
                try: self.jobs.put(request,timeout=.02)
                except queue.Full: continue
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

    def close(self):
        self.stop.set()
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
