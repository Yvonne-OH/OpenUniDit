"""One BOS download scheduler per training job and node.

Rank dispatchers use a bounded number of request slots. Only this process
creates download workers. Requests and replies are private mailboxes in the
node's local cache directory.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time

from .resilient import _event, _root, block_key


_CACHE_IDLE_SECONDS = 30.
_CACHE_SWEEP_SECONDS = 10.


def job_cache_root(base, budget, concurrency):
    fields = ('TORCHELASTIC_RUN_ID', 'MASTER_ADDR', 'MASTER_PORT')
    identity = [os.environ.get(name, '') for name in fields]
    suffix = hashlib.sha256(json.dumps([identity, budget, concurrency]).encode()).hexdigest()[:20]
    return _root({'cache_dir': str(base / ('node-download-' + suffix))})


def _write(path, value):
    tmp = path.with_suffix('.tmp')
    try:
        tmp.write_text(json.dumps(value))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _launch(root, concurrency):
    fd = os.open(root / 'scheduler.lock', os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        env = dict(os.environ)
        repo = str(Path(__file__).resolve().parents[2])
        env['PYTHONPATH'] = os.pathsep.join(dict.fromkeys([repo, *map(str, sys.path)]))
        return subprocess.Popen(
            [sys.executable, '-m', 'data.sdk.node_download', str(root), str(concurrency), str(fd)],
            pass_fds=(fd,), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, env=env,
        )
    finally:
        # The elected child inherits the locked description.
        os.close(fd)


def _request_path(owner, slot):
    suffix = f'-{slot}' if slot else ''
    return owner / f'download-request{suffix}.json'


def _result_path(request):
    return request.with_name(request.name.replace('download-request', 'download-result', 1))


class NodeDownloadClient:
    def __init__(self, owner, concurrency):
        self.owner = Path(owner)
        self.root = self.owner.parent
        self.concurrency = concurrency
        self.request_id = 0
        self.submitted = {}
        self.child = None
        self.next_check = 0.

    def submit(self, spec, *, slot=0):
        self.request_id += 1
        self.submitted[slot] = self.request_id, time.time()
        _write(_request_path(self.owner, slot), [self.request_id, spec])

    def poll(self, *, slot=0):
        now = time.monotonic()
        if now >= self.next_check:
            self.next_check = now + 1.
            if self.child is None or self.child.poll() is not None:
                self.child = _launch(self.root, self.concurrency)
        expected_id, started = self.submitted[slot]
        request = _request_path(self.owner, slot)
        try:
            request_id, result = json.loads(_result_path(request).read_text())
            if request_id == expected_id:
                return result
        except FileNotFoundError:
            pass
        # Scheduler death is recoverable: the next election replays its
        # outstanding slots. A locally wedged service cannot stall PFS.
        try:
            heartbeat = (self.root / 'scheduler-heartbeat').stat().st_mtime
        except FileNotFoundError:
            heartbeat = started
        if time.time() - max(heartbeat, started) > 20.:
            request.unlink(missing_ok=True)
            return False, 'PrefetchDeadline', None
        raise queue.Empty

    def close(self):
        for slot in self.submitted:
            _request_path(self.owner, slot).unlink(missing_ok=True)
        self.submitted.clear()
        if self.child is not None:
            self.child.poll()


def _live_owner(owner):
    try:
        with (owner / 'owner.lock').open('rb') as marker:
            try:
                fcntl.flock(marker, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    except FileNotFoundError:
        pass
    return False


def _reclaim_cache(root, *, idle_seconds):
    from .node_cache import NodeCache

    shared = root / 'shared-v1'
    if not shared.is_dir():
        return
    try:
        cache = NodeCache({'node_cache_dir': str(shared), 'node_cache_bytes': 0})
        cache.reclaim_unused(idle_seconds=idle_seconds)
    except TimeoutError:
        pass  # Retry on the next sweep if downloads are using the ledger.
    except (OSError, ValueError) as exc:
        _event(root, 'node_cache_reclaim_error', error=type(exc).__name__)


def _reclaim_stopped_caches(root):
    for previous in root.parent.glob('node-download-*'):
        if previous == root or previous.is_symlink():
            continue
        try:
            with (previous / 'scheduler.lock').open('rb') as marker:
                fcntl.flock(marker, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if not any(_live_owner(owner) for owner in previous.glob('async-rank*')):
                    _reclaim_cache(previous, idle_seconds=0.)
        except (FileNotFoundError, BlockingIOError):
            continue
        except OSError as exc:
            _event(root, 'node_cache_reclaim_error', error=type(exc).__name__)


def _serve(root, concurrency):
    from .async_cache import DownloadProcess
    workers = [DownloadProcess() for _ in range(concurrency)]
    active = {}
    last_scheduled = {}
    completed = {}
    sequence = 0
    peak_active = 0
    idle_since = time.monotonic()
    next_heartbeat = 0.
    next_cache_sweep = idle_since + _CACHE_SWEEP_SECONDS
    heartbeat = root / 'scheduler-heartbeat'
    _event(root, 'node_scheduler_started', concurrency=concurrency)
    try:
        _reclaim_stopped_caches(root)
        while True:
            now = time.monotonic()
            if now >= next_heartbeat:
                heartbeat.touch()
                next_heartbeat = now + 1.
            owners = {p for p in root.glob('async-rank*') if _live_owner(p)}
            last_scheduled = {p: n for p, n in last_scheduled.items() if p in owners}
            completed = {p: n for p, n in completed.items() if p.parent in owners}
            for worker, (request, request_id, _) in list(active.items()):
                if request.parent not in owners or not request.is_file():
                    worker.close()
                else:
                    try:
                        result = worker.poll()
                    except queue.Empty:
                        continue
                    except (OSError, ValueError):
                        worker.close()
                        result = False, 'PrefetchDeadline', None
                    try:
                        _write(_result_path(request), [request_id, result])
                    except FileNotFoundError:
                        pass
                    completed[request] = request_id
                del active[worker]

            free = [worker for worker in workers if worker not in active]
            if free:
                busy_slots = {request for request, _, _ in active.values()}
                busy_blocks = {key for _, _, key in active.values()}
                pending = {}
                for owner in owners:
                    ready = []
                    for request in sorted(owner.glob('download-request*.json')):
                        if request in busy_slots:
                            continue
                        try:
                            request_id, spec = json.loads(request.read_text())
                        except FileNotFoundError:
                            continue
                        if request not in completed:
                            try:
                                prev_id, _ = json.loads(_result_path(request).read_text())
                            except FileNotFoundError:
                                prev_id = None
                            completed[request] = prev_id
                        if completed[request] != request_id:
                            ready.append((request, request_id, spec, block_key(spec)))
                    if ready:
                        pending[owner] = ready

                for worker in free:
                    choice = None
                    for owner in sorted(pending, key=lambda p: (last_scheduled.get(p, -1), p)):
                        found = next((i for i, job in enumerate(pending[owner])
                                      if job[3] not in busy_blocks), None)
                        if found is not None:
                            choice = pending[owner].pop(found)
                            if not pending[owner]:
                                del pending[owner]
                            break
                    if choice is None:
                        break
                    request, request_id, spec, key = choice
                    try:
                        worker.submit(spec)
                    except OSError:
                        worker.close()
                        try:
                            _write(_result_path(request), [request_id, [False, 'PrefetchDeadline', None]])
                        except FileNotFoundError:
                            pass
                        completed[request] = request_id
                    else:
                        active[worker] = request, request_id, key
                        busy_blocks.add(key)
                    last_scheduled[request.parent] = sequence
                    sequence += 1
            if len(active) > peak_active:
                peak_active = len(active)
                _event(root, 'node_scheduler_peak', active=peak_active, capacity=concurrency)
            if owners:
                idle_since = now
                if now >= next_cache_sweep:
                    _reclaim_cache(root, idle_seconds=_CACHE_IDLE_SECONDS)
                    next_cache_sweep = now + _CACHE_SWEEP_SECONDS
            elif now - idle_since > 5.:
                _reclaim_cache(root, idle_seconds=0.)
                return
            time.sleep(.02 if active or owners else .2)
    finally:
        for worker in workers:
            worker.close()
        heartbeat.unlink(missing_ok=True)


if __name__ == '__main__':
    root, concurrency, lock = sys.argv[1:]
    try:
        # A lower CPU scheduling priority keeps PFS decode ahead under contention.
        os.nice(10)
        _serve(Path(root), int(concurrency))
    finally:
        os.close(int(lock))
