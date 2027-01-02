"""CPU-only regressions for the deployed copy32 path. No site files or network."""
import contextlib
import datetime
import json
import logging
import os
from pathlib import Path
import queue
import socket
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import slow16
from data.sdk.async_cache import ReadyDispatcher
from optimizations.dual185 import Dual, Unavailable
from optimizations.dual_runtime185 import Loader, _YieldReplay
from optimizations.pfs_reader185 import _take
from optimizations.ready_switch185 import ReadySwitch

BUCKET = '1024_square'
TAG = (0, 88004)
MANIFEST = 'a' * 64


def batch():
    return {'pixel_values': np.broadcast_to(0, (4, 3, 1, 1024, 1024))}


def make_dual(root, rank, vote, load):
    # Synthetic IDs: 925 bound BOS, 926..930 PFS. No production ledger.
    groups = [('bos', BUCKET)] + [('pfs', BUCKET)] * 5
    rows = np.arange(len(groups) * 1024, dtype=np.int32).reshape(-1, 256, 4)
    base = NS(capacity=925, ledger=root, groups=[(BUCKET, i) for i in range(925)])
    return Dual(base, groups, rows, MANIFEST, load, rank, vote, (TimeoutError, Unavailable))


def distributed_case(rank, folder):
    root = Path(folder)
    dist.init_process_group('gloo', init_method=(root / 'sync').as_uri(), rank=rank,
                            world_size=2, timeout=datetime.timedelta(seconds=30))
    try:
        def vote(values):
            tensor = torch.tensor(values, dtype=torch.int32)
            dist.all_reduce(tensor, op=dist.ReduceOp.MIN)
            return tensor.tolist()

        for restart in range(2):
            calls = []

            def load(source, key, ids, end):
                gid = int(ids[0]) // 1024 + 925
                if source == 'bos':
                    if rank == 1:
                        raise Unavailable()
                else:
                    calls.append(gid)
                    if rank == 1 and gid < 929:
                        raise TimeoutError()
                return batch()

            dual = make_dual(root, rank, vote, load)
            try:
                dual.consensus()
                gid, _ = dual.replace(TAG, BUCKET)
                assert gid == 929
                assert calls == ([929] if restart else [926, 927, 928, 929])
                assert len(dual.log) == len(dual.used) == 5
                assert dual.log['0-88004-1']['replaces_bos'] == 925
                assert dual.log['0-88004-4']['skips_group'] == 928
                dual.consensus()
            finally:
                dual.close()
            dist.barrier()
    finally:
        dist.destroy_process_group()


class Copy32(unittest.TestCase):
    def test_chain_and_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            entry = dict(group=925, original=BUCKET, actual=BUCKET, manifest=MANIFEST)
            (Path(folder) / '0-88004-0.json').write_text(json.dumps(entry))
            mp.spawn(distributed_case, args=(folder,), nprocs=2)

    def test_config_and_exhaustion_fail_closed(self):
        for error, message in [(ValueError, 'fatal reserve'), (TimeoutError, 'no unused')]:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as folder:
                def fail(*args):
                    raise error()

                d = make_dual(Path(folder), 0, lambda v: v, fail)
                try:
                    with self.assertRaisesRegex(RuntimeError, message):
                        d.replace(TAG, BUCKET)
                    self.assertEqual(len(d.used), 1 if error is ValueError else 5)
                finally:
                    d.close()

    def test_fast_vote_then_rescue(self):
        # Drive the real MIN payload with a virtual clock. A late peer vetoes
        # one round of grace. A common main batch bypasses standby altogether.
        for common in (False, True):
            t = [0.]
            cursor = NS(epoch=0, frontier=TAG[1], length=90000)
            dispatcher = ReadyDispatcher.__new__(ReadyDispatcher)
            dispatcher.dual = True
            dispatcher.blocked_frontier = dispatcher.rescue_head = None
            dispatcher.decode_cursor = cursor
            dispatcher.rescue_seconds = 30
            dispatcher.prefetcher = NS(runtime={}, requests={}, blocks={}, failure=lambda _: None)
            spec = dict(bucket='fake', key='x', manifest_sha256='b'*64, block_offset=0, block_size=1)
            dispatcher.specs_fn = lambda _: [spec]
            pending = [(TAG, [(0, TAG[1], 7)], [spec])]
            sw = ReadySwitch.__new__(ReadySwitch)
            sw.stream = NS(cursor=cursor, sampler=NS(order={TAG[1]: BUCKET, TAG[1]+1: BUCKET}),
                           _dispatcher=dispatcher, logger=logging.getLogger('fast32'),
                           _check_dispatcher=lambda: None)
            sw.width, sw.period, sw.limit, sw.rank = 2, 2000, 2, 0
            sw.arrived, sw.items, sw.inbox = {}, {}, queue.SimpleQueue()
            sw.error = sw.partner = None
            sw.dual = NS(latest={}, observe=lambda *a, **k: None, fill=lambda: None,
                         replace=lambda *a: (926, batch()))
            if common:
                sw.items[TAG[1]+1] = ((0, TAG[1]+1), batch(), None)

            def vote(values):
                if t[0] < .35:
                    values[0] = min(1, values[0])
                return values

            def poll(_):
                t[0] += .1
                rescue = dispatcher._rescue(pending)
                if t[0] < .45:
                    self.assertIsNone(rescue)
                if rescue:
                    self.assertEqual(rescue[0][2][0], 'reserve185')
                    sw.items[TAG[1]] = (TAG, None, {'category': 'quarantine'})

            sw._vote = vote
            with patch('optimizations.ready_switch185.time', NS(monotonic=lambda: t[0], sleep=poll)):
                tag, _, error = sw.select()
            self.assertIsNone(error)
            self.assertEqual(tag, (0, TAG[1] + int(common)))
            self.assertAlmostEqual(t[0], 0 if common else .5)

    def test_replay_admission_and_read_deadline(self):
        with tempfile.TemporaryDirectory() as tmp:
            loader = Loader.__new__(Loader)
            loader.admission = Path(tmp)
            loader.local = threading.local()
            with loader.replay_scope(0):
                peer = Loader.__new__(Loader)
                peer.local, peer.admission = threading.local(), loader.admission
                with self.assertRaises(_YieldReplay):
                    peer._yield_check()
            peer._yield_check()
        a, b = socket.socketpair()
        with a, b, self.assertRaises(TimeoutError):
            _take(a, 1, time.monotonic() + .02)

    def test_health_counts_redaction_and_cleanup(self):
        rows = {i: dict(ready=False, not_before=0) for i in range(6)}
        rows[3]['not_before'] = time.monotonic() + 100
        rows[4]['ready'] = True
        rows[5]['failure'] = 'bad'
        pre = NS(inflight={0: 1, 1: 2}, blocks=rows, closed=False, node_download=True)
        stream = NS(optional_bos=False, _dispatcher=NS(prefetcher=pre))
        self.assertEqual(slow16._counts(lambda: stream),
                         dict(queued=1, inflight=2, retry_wait=1, pending=4))
        self.assertIsNone(slow16._counts(lambda: None)['pending'])
        if Path('/proc/self/status').is_file():
            self.assertGreater(slow16._status()['threads'], 0)
            self.assertGreater(slow16._status()['rss_mib'], 0)
        with tempfile.TemporaryDirectory() as tmp:
            with contextlib.ExitStack() as cleanup:
                gate = threading.Event()
                th = threading.Thread(target=gate.wait, name='not_for_logs')
                th.start()
                cleanup.callback(th.join)
                cleanup.callback(gate.set)
                sampler = slow16.start_health(cleanup, tmp, 0, lambda: 11, lambda: stream, lambda: None)
                end = time.monotonic() + 3
                while time.monotonic() < end and not any(Path(tmp).glob('health28/*.jsonl')):
                    time.sleep(.02)
                snap = slow16._frames25(threading.get_ident())
                self.assertNotIn(th.name, json.dumps(snap))
                self.assertNotIn(os.getcwd(), json.dumps(snap))
            sampler.join(2)
            self.assertFalse(sampler.is_alive())
            row = json.loads(next(Path(tmp).glob('health28/*.jsonl')).read_text())
            self.assertEqual((row['step'], row['pending']), (11, 4))


if __name__ == '__main__':
    unittest.main()
