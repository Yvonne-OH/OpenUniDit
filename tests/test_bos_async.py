"""Real worker/socket tests for fixed quotas, cache lifetime and exact replay."""
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import queue
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import torch
from data.sdk.async_cache import BlockPrefetcher, PrefetchFailure
from data.sdk.resilient import block_key, read_sample
from optimizations.bos_ready_stream import BosReadyDataStream, ReadyDispatcher
from optimizations.ready_data_stream import REQUEST_KEY, TaggedDataError


class Sampler:
    seed=42;world_size=1;rank=0;batch_size=1
    def __init__(self,n): self.n=n;self.start=0
    def __len__(self): return self.n
    def set_start_batch(self,offset,epoch=0): self.start=offset
    def __iter__(self):
        for i in range(self.start,self.n): yield [i]


class Dataset:
    def __init__(self,cfg,spec,n=20,bos=(0,3,8,12),bad=None):
        self.bos_config=cfg;self.spec=spec;self.n=n;self.bos=set(bos);self.bad=bad
    def __len__(self):return self.n
    def bos_prefetch_specs(self,indices):
        return [dict(self.spec,key=f'{i}.tar') for i in indices if i in self.bos]
    def __getitem__(self,i):
        if i==self.bad: raise ValueError('invalid image')
        specs=self.bos_prefetch_specs([i])
        if specs:
            assert self.bos_config['cache_only'], 'decoder must never download'
            read_sample(dict(specs[0],runtime=self.bos_config))
        return i


def collate(items): return {'values':items}


class IdleDataset(Dataset):
    def bos_prefetch_specs(self,indices):
        time.sleep(60)
        return []


def orphan_driver(base,pipe):
    cfg={'cache_dir':base,'cache_bytes':1024,'async_prefetch':{'enabled':True}}
    stream=BosReadyDataStream(IdleDataset(cfg,{},n=4,bos=()),Sampler(4),{'num_workers':2},
                             logging.getLogger('orphan-test'),collate_fn=collate)
    pipe.send(([p.pid for p in stream.iterator.raw._workers],str(stream._cache)))
    time.sleep(60)


def exited_worker(commands,results):
    os._exit(7)


def cache_publish_retry_worker(commands,results):
    first=True
    while True:
        spec=commands.get()
        if spec is None:return
        if first:
            first=False;results.put((False,'CachePublishFailed',None))
        else:
            read_sample(spec);results.put((True,None,None))


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.blob=b'valid image bytes for cache testing'
        cls.network={'delay':0.,'status':206,'calls':0}
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*_):pass
            def do_GET(self):
                cls.network['calls']+=1
                time.sleep(cls.network['delay'])
                code=(503 if cls.network['calls'] <= cls.network.get('fail_first',0) else cls.network['status'])
                if self.path.split('?', 1)[0].rsplit('/', 1)[-1] in cls.network.get('missing_objects', ()):
                    code = 404
                self.send_response(code)
                self.send_header('Content-Length',str(len(cls.blob)))
                self.send_header('Content-Range',f'bytes 0-{len(cls.blob)-1}/{len(cls.blob)}')
                self.end_headers()
                try:self.wfile.write(cls.blob)
                except (BrokenPipeError,ConnectionResetError):pass
        cls.server=ThreadingHTTPServer(('0.0.0.0',0),Handler)
        threading.Thread(target=cls.server.serve_forever,daemon=True).start()
    @classmethod
    def tearDownClass(cls):cls.server.shutdown();cls.server.server_close()
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();root=Path(self.tmp.name)
        self.network.update(delay=0.,status=206,calls=0,fail_first=0,missing_objects=())
        cred=root/'cred.json';cred.write_text(json.dumps({'ak':'fake-only','sk':'fake-only'}))
        addr=socket.gethostbyname(socket.gethostname())
        self.cfg={'credentials_file':str(cred),'connection':{'endpoint':f'http://{addr}:{self.server.server_port}',
                  'route':'private','path_style':True,'timeout':1},'cache_dir':str(root/'cache'),
                  'cache_bytes':len(self.blob)*2,'sample_deadline_seconds':10,'retry_budget_seconds':3,
                  'max_attempts':1,'async_prefetch':{'enabled':True,'lookahead_batches':8,'ready_queue_batches':2}}
        self.spec=dict(bucket='test',key='test.tar',offset=0,size=len(self.blob),block_offset=0,block_size=len(self.blob),
                       sha256=hashlib.sha256(self.blob).hexdigest(),manifest_sha256='test')
        self.streams=[]
    def tearDown(self):
        for s in self.streams:s.close()
        self.tmp.cleanup()
    def stream(self,data=None,state=None):
        data=data or Dataset(self.cfg,self.spec)
        s=BosReadyDataStream(data,Sampler(len(data)),dict(num_workers=2,prefetch_factor=2,dataloader_timeout_seconds=25),
            logging.getLogger('bos-async-test'),resume_state=state,collate_fn=collate)
        self.streams.append(s);return s

    def test_slow_bos_does_not_block_pfs_and_exact_epoch(self):
        self.network['delay']=.7
        s=self.stream();start=time.monotonic()
        first=s.next_batch()
        self.assertNotIn(first['values'][0],s.data.bos)
        self.assertLess(time.monotonic()-start,.7)
        values=first['values']+[s.next_batch()['values'][0] for _ in range(19)]
        self.assertEqual(sorted(values),list(range(20)))
        self.assertEqual(len(values),len(set(values)))
        self.assertEqual(s.cursor.frontier,20)
        # Second epoch uses exactly the same finite quota; no stale requests.
        second=[s.next_batch()['values'][0] for _ in range(20)]
        self.assertEqual(sorted(second),list(range(20)))
        self.assertEqual(s.cursor.epoch,1)

    def test_prefill_pending_checkpoint_and_resume(self):
        s=self.stream();before=s.state_dict()
        self.assertTrue(s.wait_ready(2,10)['ready'])
        self.assertEqual(s.state_dict(),before)
        consumed=[s.next_batch()['values'][0] for _ in range(5)]
        pending=s.next_batch()
        state=json.loads(json.dumps(s.state_dict(pending_batch=pending)))
        s.close()
        r=self.stream(state=state)
        rest=[r.next_batch()['values'][0] for _ in range(15)]
        self.assertEqual(sorted(consumed+rest),list(range(20)))
        self.assertIn(pending['values'][0],rest)

    def test_deferral_and_restart(self):
        s=self.stream();b=s.next_batch();s.defer_batch(b)
        self.assertIs(s.next_batch(),b)
        s.defer_batch(b);s.restart()
        values=[s.next_batch()['values'][0] for _ in range(20)]
        self.assertEqual(sorted(values),list(range(20)))

    def test_fatal_bos_never_substitutes_or_marks_consumed(self):
        self.network['status']=403
        s=self.stream(Dataset(self.cfg,self.spec,n=3,bos=(0,)))
        got=[]
        with self.assertRaises(PrefetchFailure):
            for _ in range(3):got+=s.next_batch()['values']
        self.assertNotIn(0,got)
        self.assertFalse(s.cursor.contains(0))
        self.assertEqual(self.network['calls'],1)

    def test_bad_pfs_fails_closed(self):
        s=self.stream(Dataset(self.cfg,self.spec,n=4,bos=(),bad=0))
        with self.assertRaises(TaggedDataError):
            for _ in range(4):s.next_batch()
        self.assertFalse(s.cursor.contains(0))

    def test_cache_budget_reference_lifetime_and_eviction(self):
        runtime=dict(self.cfg,cache_only=False)
        p=BlockPrefetcher(runtime,{})
        try:
            a=dict(self.spec);b=dict(self.spec,key='b.tar');c=dict(self.spec,key='c.tar')
            self.assertTrue(p.admit((0,0),[a]))
            self.assertTrue(p.admit((0,1),[a,b]))
            self.assertFalse(p.admit((0,2),[c]))
            deadline=time.monotonic()+15
            while not p.ready((0,1)) and time.monotonic()<deadline:p.poll();time.sleep(.01)
            self.assertTrue(p.ready((0,1)))
            p.release((0,0));self.assertTrue((p.root/(block_key(a)+'.block')).exists())
            p.release((0,1));self.assertFalse(list(p.root.glob('*.block')))
            self.assertTrue(p.admit((0,2),[c]))
            self.assertLessEqual(p.stats['peak_reserved_bytes'],runtime['cache_bytes'])
        finally:p.close()

    def test_parent_kill_releases_workers_and_cache(self):
        import multiprocessing as mp
        import signal
        import psutil
        from data.sdk.async_cache import new_cache,remove_cache
        base=Path(self.tmp.name)/'orphan';base.mkdir(mode=0o700)
        ctx=mp.get_context('fork');rx,tx=ctx.Pipe(False)
        process=ctx.Process(target=orphan_driver,args=(str(base),tx));process.start()
        pids=[]
        def alive(pid):
            try:return psutil.Process(pid).status()!=psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:return False
        try:
            self.assertTrue(rx.poll(15));pids,cache=rx.recv()
            os.kill(process.pid,signal.SIGKILL);process.join(5)
            deadline=time.monotonic()+8
            while any(alive(pid) for pid in pids) and time.monotonic()<deadline:time.sleep(.1)
            self.assertFalse(any(alive(pid) for pid in pids))
            path,fd=new_cache(base,99)
            self.assertFalse(Path(cache).exists());remove_cache(path,fd)
        finally:
            if process.is_alive():process.kill();process.join(5)
            for pid in pids:
                if alive(pid):os.kill(pid,signal.SIGKILL)
            rx.close();tx.close()

    def test_worker_exit_is_not_reported_as_network_timeout(self):
        p=BlockPrefetcher(self.cfg,{},worker_target=exited_worker)
        try:
            p.admit((0,0),[self.spec]);deadline=time.monotonic()+15
            with self.assertRaisesRegex(PrefetchFailure,'PrefetchWorkerExit7'):
                while time.monotonic()<deadline:p.poll();time.sleep(.01)
        finally:p.close()

    def test_cache_publish_failure_is_retryable(self):
        p=BlockPrefetcher(self.cfg,{'retry_cooldown_seconds':.01},worker_target=cache_publish_retry_worker)
        try:
            p.admit((0,0),[self.spec]);deadline=time.monotonic()+15
            while not p.ready((0,0)) and time.monotonic()<deadline:p.poll();time.sleep(.01)
            self.assertTrue(p.ready((0,0)))
            self.assertEqual(p.stats['retry_rounds'],1)
        finally:p.close()

    def test_cache_only_never_falls_back_to_network(self):
        with self.assertRaises(Exception):read_sample(dict(self.spec,runtime=dict(self.cfg,cache_only=True)))
        self.assertEqual(self.network['calls'],0)

    def test_transient_background_round_recovers(self):
        self.network['fail_first']=1
        self.cfg['async_prefetch']['retry_cooldown_seconds']=.02
        s=self.stream(Dataset(self.cfg,self.spec,n=8,bos=(0,)))
        got=[s.next_batch()['values'][0] for _ in range(8)]
        self.assertEqual(sorted(got),list(range(8)))
        self.assertEqual(s._dispatcher.prefetcher.stats['retry_rounds'],1)

    def test_orphan_cleanup_preserves_live_cache(self):
        from data.sdk.async_cache import new_cache, remove_cache
        base=Path(self.tmp.name)/'owned';base.mkdir()
        a,fd=new_cache(base,0)
        b,fd2=new_cache(base,1)
        self.assertTrue(a.exists())
        os.close(fd)  # simulate a terminated owner
        c,fd3=new_cache(base,2)
        self.assertFalse(a.exists());self.assertTrue(b.exists())
        remove_cache(b,fd2);remove_cache(c,fd3)

    def test_bounded_dispatch_preserves_every_rank_original_requests(self):
        from data.samplers.bucket_sampler import BucketBatchSampler
        from optimizations.ready_data_stream import ConsumptionCursor,_TaggedSampler
        from collections import Counter
        class Ready:
            def __init__(self):self.blocks={};self.requests={};self.stats=Counter()
            def admit(self,tag,specs):self.requests[tag]=True;return True
            def ready(self,tag):return tag in self.requests
            def release(self,tag):self.requests.pop(tag,None)
            def poll(self):pass
            def close(self):pass
        all_expected=[];all_actual=[]
        for rank in range(4):
            sampler=BucketBatchSampler({'256_square':list(range(33)),'512_square':list(range(33,103))},
                batch_size=2,rank=rank,world_size=4,seed=19)
            expected=list(sampler)
            q=queue.Queue(3)
            dispatcher=ReadyDispatcher(_TaggedSampler(sampler,ConsumptionCursor(0,len(sampler))),
                lambda indices:[{'bos':True}] if (indices[0][0] if isinstance(indices[0],tuple) else indices[0])%3==0 else [],
                q,Ready(),{'lookahead_batches':5,'max_pfs_streak':2},1)
            dispatcher.start();seen={}
            try:
                for _ in expected:
                    batch=q.get(timeout=5);tag=tuple(batch[0][:2]);self.assertNotIn(tag,seen)
                    seen[tag]=[x[2] for x in batch];dispatcher.release(tag)
                self.assertIsNone(q.get(timeout=5))
                self.assertEqual([seen[(0,i)] for i in range(len(expected))],expected)
                all_expected.extend(repr(x) for b in expected for x in b)
                all_actual.extend(repr(x) for b in seen.values() for x in b)
            finally:dispatcher.close()
        # Includes any intentional existing sampler wrap/borrow occurrences.
        self.assertEqual(Counter(all_expected),Counter(all_actual))

    def test_hard_deadline_kills_downloader(self):
        self.network['delay']=5
        runtime=dict(self.cfg,sample_deadline_seconds=.3)
        p=BlockPrefetcher(runtime,{'max_download_rounds':1})
        start=time.monotonic()
        try:
            p.admit((0,0),[self.spec])
            with self.assertRaises(PrefetchFailure):
                while time.monotonic()-start<3:p.poll();time.sleep(.02)
            self.assertLess(time.monotonic()-start,2)
        finally:p.close()

if __name__=='__main__':unittest.main()
