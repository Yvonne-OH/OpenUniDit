"""One BOS download scheduler per training job and node.

Rank dispatchers submit at most one cached-block request each. Only this
process creates download workers. Requests and replies are private, bounded
mailboxes in the node's local cache directory.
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

from .resilient import _event, _lease, _root, block_key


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


class NodeDownloadClient:
    def __init__(self, owner, concurrency):
        self.owner = Path(owner)
        self.root = self.owner.parent
        self.concurrency = concurrency
        self.request_id = 0
        self.child = None
        self.next_check = 0.

    def submit(self, spec):
        self.request_id += 1
        self.started = time.time()
        _write(self.owner / 'download-request.json', [self.request_id, spec])

    def poll(self):
        now = time.monotonic()
        if now >= self.next_check:
            self.next_check = now + 1.
            if self.child is None or self.child.poll() is not None:
                self.child = _launch(self.root, self.concurrency)
        try:
            request_id, result = json.loads((self.owner / 'download-result.json').read_text())
            if request_id == self.request_id:
                return result
        except FileNotFoundError:
            pass
        # Scheduler death is recoverable: the next election replays the
        # outstanding mailbox. A locally wedged service cannot stall PFS.
        try:
            heartbeat = (self.root / 'scheduler-heartbeat').stat().st_mtime
        except FileNotFoundError:
            heartbeat = self.started
        if time.time() - max(heartbeat, self.started) > 20.:
            self.close()
            return False, 'PrefetchDeadline', None
        raise queue.Empty

    def close(self):
        (self.owner / 'download-request.json').unlink(missing_ok=True)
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


def _serve(root, concurrency):
    from .async_cache import DownloadProcess
    workers = [DownloadProcess() for _ in range(concurrency)]
    active = {}
    last_scheduled = {}
    completed = {}
    sequence = 0
    idle_since = time.monotonic()
    next_heartbeat = 0.
    heartbeat = root / 'scheduler-heartbeat'
    _event(root, 'node_scheduler_started', concurrency=concurrency)
    try:
        while True:
            now = time.monotonic()
            if now >= next_heartbeat:
                heartbeat.touch()
                next_heartbeat = now + 1.
            owners = {p for p in root.glob('async-rank*') if _live_owner(p)}
            last_scheduled = {p: n for p, n in last_scheduled.items() if p in owners}
            completed = {p: n for p, n in completed.items() if p in owners}
            occupied = set()
            for worker, (owner, request_id, _) in list(active.items()):
                if owner not in owners or not (owner / 'download-request.json').is_file():
                    worker.close()
                else:
                    try:
                        result = worker.poll()
                    except queue.Empty:
                        occupied.add(owner)
                        continue
                    except (OSError, ValueError):
                        worker.close()
                        result = False, 'PrefetchDeadline', None
                    try:
                        _write(owner / 'download-result.json', [request_id, result])
                    except FileNotFoundError:
                        pass
                    completed[owner] = request_id
                del active[worker]

            busy_blocks = {key for _, _, key in active.values()}
            for worker in workers:
                if worker in active:
                    continue
                for owner in sorted(owners - occupied, key=lambda p: (last_scheduled.get(p, -1), p)):
                    try:
                        request_id, spec = json.loads((owner / 'download-request.json').read_text())
                    except FileNotFoundError:
                        continue
                    if completed.get(owner) == request_id:
                        continue
                    if owner not in completed:
                        try:
                            prev_id, _ = json.loads((owner / 'download-result.json').read_text())
                        except FileNotFoundError:
                            prev_id = None
                        if prev_id == request_id:
                            completed[owner] = request_id
                            continue
                    key = block_key(spec)
                    if key in busy_blocks:
                        continue
                    try:
                        worker.submit(spec)
                    except OSError:
                        worker.close()
                        try:
                            _write(owner / 'download-result.json', [request_id, [False, 'PrefetchDeadline', None]])
                        except FileNotFoundError:
                            pass
                        completed[owner] = request_id
                    else:
                        active[worker] = owner, request_id, key
                        busy_blocks.add(key)
                    occupied.add(owner)
                    last_scheduled[owner] = sequence
                    sequence += 1
                    break
            if owners:
                idle_since = now
            elif now - idle_since > 5.:
                shared = root / 'shared-v1'
                if shared.is_dir():
                    from .node_cache import NodeCache
                    try:
                        with _lease(shared, 'ledger', 1, time.monotonic()+.2):
                            # No admitted readers can join while the ledger is held.
                            cache = NodeCache({'node_cache_dir': str(shared), 'node_cache_bytes': 0})
                            if not cache._claims():
                                for block in shared.glob('*.block'):
                                    if block.stat().st_nlink == 1:
                                        block.unlink()
                    except TimeoutError:
                        pass  # A new training client owns the cache now.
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
