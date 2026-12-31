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
import random
import subprocess
import sys
import time

from .resilient import _event, _root, adjacent_ranges, block_key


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
        # The pod's usercustomize imports Torch over PFS. Keep fault tolerance
        # in the trainer and pass its import paths explicitly to SDK children.
        env['PYTHONNOUSERSITE'] = '1'
        env['PYTHONDONTWRITEBYTECODE'] = '1'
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
        for slot in list(self.submitted):
            self.cancel(slot)
        if self.child is not None:
            self.child.poll()

    def cancel(self, slot):
        _request_path(self.owner, slot).unlink(missing_ok=True)
        self.submitted.pop(slot, None)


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


class EndpointGate:
    """One breaker per node. Heartbeats and cached decode remain independent."""

    def __init__(self, root):
        self.root = root
        self.failures = 0
        self.retry_at = 0.
        self.delay = 30.
        self.probe = None

    def limit(self, free, active, now):
        if not self.retry_at:
            return free
        return free[:1] if not active and now >= self.retry_at else []

    def started(self, worker):
        if self.retry_at:
            self.probe = worker

    def finish(self, worker, result, now):
        from .async_cache import endpoint_failure

        probing = worker is self.probe
        if probing:
            self.probe = None
        if result is None or (self.retry_at and not probing):
            return
        ok, code, status = result
        if not ok and endpoint_failure(code, status):
            self.failures += 1
            if probing or self.failures >= 4:
                wait = self.delay + random.uniform(0., self.delay * .25)
                self.retry_at = now + wait
                self.delay = min(300., self.delay * 2)
                _event(self.root, 'node_endpoint_backoff', code=code, status=status,
                       cooldown_seconds=round(wait, 2))
        elif ok or (probing and status is not None):
            if probing:
                _event(self.root, 'node_endpoint_recovered')
            self.failures = 0
            self.retry_at = 0.
            self.delay = 30.
        elif probing:
            self.retry_at = now + self.delay


def _coalescing_identity(spec):
    cfg = spec['runtime']
    options = cfg.get('async_prefetch', {})
    if (not options.get('coalesce_ranges') or options.get('read_range') != 'image'
            or not cfg.get('node_cache_dir') or spec['offset'] != spec['block_offset']
            or spec['size'] != spec['block_size']):
        return None
    return (spec['bucket'], spec['key'], spec['manifest_sha256'],
            {key: value for key, value in cfg.items() if key != 'cache_dir'})


def _take_group(first, pending, busy_blocks):
    spec = first[2]
    identity = _coalescing_identity(spec)
    if identity is None:
        return [first]
    candidates = {id(spec): first}
    keys = {first[3], *busy_blocks}
    for jobs in pending.values():
        for job in jobs:
            if job[3] not in keys and _coalescing_identity(job[2]) == identity:
                candidates[id(job[2])] = job
                keys.add(job[3])
    group = next(group for group in adjacent_ranges(job[2] for job in candidates.values())
                 if any(member is spec for member in group))
    joined = [candidates[id(member)] for member in group if member is not spec]
    for job in joined:
        owner = job[0].parent
        pending[owner].remove(job)
        if not pending[owner]:
            del pending[owner]
    return [first, *joined]


def _complete(live, outcomes, completed):
    for (request, request_id, _, _), outcome in zip(live, outcomes):
        try:
            _write(_result_path(request), [request_id, outcome])
        except FileNotFoundError:
            pass
        completed[request] = request_id


def _startup_slots(free, starting):
    """Reuse warm workers first. Allow at most four concurrent Python startups per node."""
    warm = [w for w in free if w.process is not None]
    cold = [w for w in free if w.process is None]
    return warm + cold[:max(0, 4 - starting)]


def _serve(root, concurrency):
    from .async_cache import DownloadProcess, PrefetchFailure, endpoint_failure
    workers = [DownloadProcess() for _ in range(concurrency)]
    active = {}
    starting = set()
    last_scheduled = {}
    completed = {}
    sequence = 0
    peak_active = 0
    gate = EndpointGate(root)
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
            for worker, jobs in list(active.items()):
                live = [job for job in jobs if job[0].parent in owners and job[0].is_file()]
                result_for_gate = None
                if not live:
                    worker.close()
                else:
                    try:
                        result = worker.poll()
                    except queue.Empty:
                        if worker.results.ready:
                            starting.discard(worker)
                        continue
                    except (OSError, ValueError, PrefetchFailure):
                        worker.close()
                        result = False, 'PrefetchDeadline', None
                    outcomes = result['outcomes'] if isinstance(result, dict) else [result] * len(jobs)
                    by_request = {job[0]: outcome for job, outcome in zip(jobs, outcomes)}
                    live_outcomes = [by_request[job[0]] for job in live]
                    _complete(live, live_outcomes, completed)
                    result_for_gate = next((outcome for outcome in live_outcomes
                                            if not outcome[0] and endpoint_failure(*outcome[1:])),
                                           next((outcome for outcome in live_outcomes if outcome[0]), live_outcomes[0]))
                gate.finish(worker, result_for_gate, now)
                starting.discard(worker)
                del active[worker]

            free = _startup_slots([w for w in workers if w not in active], len(starting))
            free = gate.limit(free, active, now)
            if free:
                busy_slots = {job[0] for jobs in active.values() for job in jobs}
                busy_blocks = {job[3] for jobs in active.values() for job in jobs}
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
                    # A recovering endpoint gets one exact request as a probe.
                    jobs = [choice] if gate.retry_at else _take_group(choice, pending, busy_blocks)
                    cold = worker.process is None
                    try:
                        if len(jobs) == 1:
                            worker.submit(choice[2])
                        else:
                            worker.submit_group([job[2] for job in jobs])
                    except (OSError, PrefetchFailure):
                        worker.close()
                        _complete(jobs, [(False, 'PrefetchDeadline', None)] * len(jobs), completed)
                    else:
                        if cold:
                            starting.add(worker)
                        gate.started(worker)
                        active[worker] = jobs
                        busy_blocks.update(job[3] for job in jobs)
                    for job in jobs:
                        last_scheduled[job[0].parent] = sequence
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
