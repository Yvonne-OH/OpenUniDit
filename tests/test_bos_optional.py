"""Actual decoder queues and HTTP outage; BOS never enters the PFS wait path."""
import json
import logging
import time
import unittest
from unittest.mock import patch
from collections import Counter
from pathlib import Path

import test_bos_async as fixture
from test_bos_async import Dataset as CacheDataset,collate
from optimizations.opportunistic_bos import IndependentQuotaSampler,OptionalBosStream,DataQuotaExhausted,_lane_state
from optimizations.ready_data_stream import REQUEST_KEY,select_data_state


class MixedDataset(CacheDataset):
    def __init__(self,cfg,spec,pfs=40,bos=16):
        super().__init__(cfg,spec,n=pfs+bos,bos=range(pfs,pfs+bos))
        self.records=[{'image_path':('bostar://' if i in self.bos else 'tar://')+str(i)} for i in range(self.n)]
        self.bucket_indices={'256_square':list(range(self.n))}
        self.mode_bucket_indices={'image:256_square':list(range(self.n))}


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):fixture.Tests.setUpClass.__func__(cls)
    @classmethod
    def tearDownClass(cls):fixture.Tests.tearDownClass.__func__(cls)
    setUp=fixture.Tests.setUp
    tearDown=fixture.Tests.tearDown

    def stream(self,data=None,state=None,epochs=1):
        data=data or MixedDataset(self.cfg,self.spec)
        sampler=IndependentQuotaSampler(data,epochs,batch_size=2,seed=42,drop_last=True)
        stream=OptionalBosStream(data,sampler,{'num_workers':2,'prefetch_factor':2},logging.getLogger('optional'),
                                 resume_state=state,signature='fixed-test',collate_fn=collate)
        self.streams.append(stream);return stream

    def drain(self,s):
        result=[]
        while True:
            try:result.append(s.next_batch())
            except DataQuotaExhausted:return result

    def test_blackholed_bos_all_pfs_crosses_multiple_windows(self):
        self.network['delay']=5
        self.cfg['async_prefetch']['lookahead_batches']=1
        s=self.stream(MixedDataset(self.cfg,self.spec,pfs=80,bos=20),epochs=2)
        before=s.state_dict();start=time.monotonic()
        self.assertTrue(s.wait_ready(2,2)['ready']);self.assertEqual(before,s.state_dict())
        batches=self.drain(s);elapsed=time.monotonic()-start
        values=[i for b in batches for i in b['values']]
        self.assertEqual(Counter(values),Counter({i:2 for i in range(80)}))
        self.assertLess(elapsed,2.)
        self.assertEqual(s.summary()['unconsumed_bos_batches'],20)
        self.assertEqual(s.summary()['unconsumed_pfs_batches'],0)
        self.assertEqual(len({tuple(b[REQUEST_KEY]) for b in batches}),80)

    def test_configured_decoded_queue_fills_without_consuming_training_quota(self):
        from optimizations.data_step_info import buffer_state
        self.cfg['async_prefetch']['decoded_queue_batches'] = 16
        stream = self.stream(MixedDataset(self.cfg, self.spec, pfs=8, bos=40))
        before = stream.state_dict()
        deadline = time.monotonic() + 12
        while stream._bos_queue.qsize() < 16 and time.monotonic() < deadline:
            time.sleep(.02)
        state = buffer_state(stream)
        self.assertEqual(state['bos_decoded_queue_batches'], 16, stream._bos_error)
        self.assertEqual(state['bos_decoded_queue_capacity'], 16)
        self.assertEqual(stream.state_dict(), before)
        self.assertEqual(state['bos_remaining_batches'], 20)

    def test_403_uses_pfs_and_recovers(self):
        self.network['status']=403
        self.cfg['async_prefetch']['retry_cooldown_seconds']=.15
        s=self.stream()
        deadline=time.monotonic()+3
        while not self.network['calls'] and time.monotonic()<deadline:time.sleep(.02)
        self.assertGreaterEqual(self.network['calls'], 1)
        first=s.next_batch()
        self.assertTrue(all(i<40 for i in first['values']))
        self.network['status']=206
        deadline=time.monotonic()+8
        while not s._bos_queue.qsize() and time.monotonic()<deadline:time.sleep(.02)
        self.assertGreater(s._bos_queue.qsize(),0,s._bos_error)
        # Ready batches still obey the configured mix. At most the first
        # three PFS choices make room for one BOS batch in this fixture.
        for _ in range(4):
            if all(i>=40 for i in s.next_batch()['values']):
                break
        else:
            self.fail('Recovered BOS was never selected')

    def test_missing_object_defers_only_one_batch_and_preserves_checkpoint_quota(self):
        self.network['missing_objects']=('12.tar',)
        s=self.stream(MixedDataset(self.cfg,self.spec,pfs=12,bos=8))
        deadline=time.monotonic()+8
        while (s._bos_deferred<1 or s._bos_queue.qsize()<2) and time.monotonic()<deadline:
            time.sleep(.02)
        values=[]
        while True:
            time.sleep(.06)
            try:values.extend(s.next_batch()['values'])
            except DataQuotaExhausted:break
        self.assertEqual(s._bos_deferred,1)
        self.assertEqual(s.summary()['unconsumed_bos_batches'],1)
        self.assertEqual(len(values),18)
        self.assertEqual(len(set(values)),18)
        self.assertNotIn(12,values)
        state=s.state_dict()
        s.close()
        self.network['missing_objects']=()
        restarted=self.stream(MixedDataset(self.cfg,self.spec,pfs=12,bos=8),state)
        deadline=time.monotonic()+8
        while not restarted._bos_queue.qsize() and time.monotonic()<deadline:
            time.sleep(.02)
        tail=restarted.next_batch()
        self.assertEqual(sorted(values+tail['values']),list(range(20)))
        self.assertEqual(restarted.summary()['unconsumed_bos_batches'],0)

    def test_killed_bos_decoder_rebuilds_without_replaying_buffered_batches(self):
        self.cfg['async_prefetch']['recovery_min_seconds']=.05
        self.cfg['async_prefetch']['recovery_max_seconds']=.2
        s=self.stream(MixedDataset(self.cfg,self.spec,pfs=32,bos=12))
        deadline=time.monotonic()+8
        while not s._bos_queue.qsize() and time.monotonic()<deadline:
            time.sleep(.02)
        self.assertGreater(s._bos_queue.qsize(),0,s._bos_error)
        s._bos_stream.iterator.raw._workers[0].kill()
        values=[]
        deadline=time.monotonic()+10
        while not s._bos_restarts and time.monotonic()<deadline and s._pfs_remaining>2:
            values.extend(s.next_batch()['values'])
            time.sleep(.12)
        self.assertGreaterEqual(s._bos_restarts,1,s._bos_error)
        while True:
            time.sleep(.12)
            try:values.extend(s.next_batch()['values'])
            except DataQuotaExhausted:break
        self.assertEqual(sorted(values),list(range(44)))

    def test_ready_bos_and_exact_pending_resume(self):
        data=MixedDataset(self.cfg,self.spec,pfs=20,bos=8)
        s=self.stream(data);deadline=time.monotonic()+5
        while s._bos_queue.qsize()<2 and time.monotonic()<deadline:time.sleep(.01)
        prefix=[]
        for _ in range(10):
            first=s.next_batch();prefix+=first['values']
            if all(i>=20 for i in first['values']):break
        else:self.fail('Ready BOS did not receive its planned slot')
        pending=s.next_batch()
        state=json.loads(json.dumps(s.state_dict(pending_batch=pending)))
        self.assertIsNotNone(select_data_state(state,'fixed-test',0,1,len(s.sampler)))
        s.close()
        r=self.stream(MixedDataset(self.cfg,self.spec,pfs=20,bos=8),state)
        # Let the independent producer keep its decoded queue full while the
        # fake training consumer runs, so every BOS request can be selected.
        rest=[]
        while True:
            time.sleep(.08)
            try:rest.append(r.next_batch())
            except DataQuotaExhausted:break
        values=prefix+[i for b in rest for i in b['values']]
        self.assertEqual(sorted(values),list(range(28)))
        self.assertEqual(len(values),len(set(values)))
        self.assertEqual(r._bos_remaining,0)

    def test_bos_sampler_never_wraps_and_pfs_excludes_bos(self):
        data=MixedDataset(self.cfg,self.spec,pfs=43,bos=11)
        for rank in range(2):
            sampler=IndependentQuotaSampler(data,2,batch_size=2,rank=rank,world_size=2)
            bos=[i for batch in sampler.bos for i in batch]
            self.assertEqual(len(bos),len(set(bos)))
            self.assertTrue(all(i>=43 for i in bos))
            self.assertTrue(all(i<43 for batch in sampler.pfs for i in batch))
            self.assertTrue(all(i<43 for pool in sampler.pfs_mode_indices.values() for i in pool))
            self.assertEqual(len(sampler),len(sampler.pfs)+len(sampler.bos))

    def test_packed_bos_plan_matches_legacy_request_ids(self):
        import random
        from optimizations.opportunistic_bos import UniqueBosSampler
        for rank in range(2):
            sampler = UniqueBosSampler({'a': list(range(111)), 'b': list(range(111, 188)), 'c': [189]},
                                       batch_size=2, bucket_batch_sizes={'b': 3},
                                       world_size=2, rank=rank, seed=42)
            for locality in (False, True):
                if locality:
                    sampler.configure_tar_locality({'block_samples': 8}, lambda xs: (
                        [0] * len(xs), [i // 13 for i in xs], [i // 2 for i in xs]))
                sampler.set_start_batch(7, epoch=1)
                seed = sampler.seed + sampler.epoch if sampler.randomize_order_on_start else sampler.seed
                rng = random.Random(seed)
                pools = {k: list(v) for k, v in sampler.bucket_indices.items()}
                for pool in pools.values():
                    rng.shuffle(pool)
                if locality:
                    sampler._activate_tar_locality(pools, dict.fromkeys(pools, 0), seed)
                order = [(k, j) for k, n in sampler._counts().items() for j in range(n)]
                rng.shuffle(order)
                expected = []
                for key, j in order[7:]:
                    size = sampler._batch_size_for_bucket(key)
                    start = (j * sampler.world_size + rank) * size
                    expected.append(pools[key][start:start+size])
                self.assertEqual(list(sampler), expected)

    def test_rollback_unfinished_window_replays_without_extra_quota(self):
        self.network['status']=403
        s=self.stream(MixedDataset(self.cfg,self.spec,pfs=6,bos=2))
        committed=s.next_batch();unfinished=[s.next_batch(),s.next_batch()]
        with self.assertRaises(DataQuotaExhausted):s.next_batch()
        for batch in reversed(unfinished):s.defer_batch(batch)
        state=s.state_dict();s.close()
        r=self.stream(MixedDataset(self.cfg,self.spec,pfs=6,bos=2),state)
        got=[i for b in self.drain(r) for i in b['values']]
        self.assertEqual(sorted(committed['values']+got),list(range(6)))

    def test_actual_training_window_stops_before_backward_and_rewinds(self):
        import ast
        self.network['status']=403
        stream=self.stream(MixedDataset(self.cfg,self.spec,pfs=6,bos=2))
        committed=[stream.next_batch(),stream.next_batch()]
        source=Path(__file__).resolve().parents[1]/'scripts/train/train_giga_exp.py'
        tree=ast.parse(source.read_text())
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        outer=next(n for n in main.body if isinstance(n,ast.While) and 'step < max_steps' in ast.unparse(n.test))
        inner=next(n for n in outer.body if isinstance(n,ast.While) and 'len(window)' in ast.unparse(n.test))
        stop=next(n for n in outer.body if isinstance(n,ast.If) and 'quota_exhausted' in ast.unparse(n.test))
        events=[]
        def fetch(index,pending):
            try:
                batch=stream.next_batch();batch['pixel_values']=batch['values']
            except DataQuotaExhausted:
                stream.quota_exhausted=True;batch=None
            return batch,(stream.epoch,stream.batch_offset),0.,0.
        scope=dict(window=[],grad_accum=2,lookahead=None,prepared_text=None,pending_batch=None,mix=None,
                   fetch_microbatch=fetch,data_wait_seconds=0.,data_wait_max=0.,data_read_seconds=0.,
                   data_read_max=0.,data_requests=0,skipped_this_update=0,consecutive_batch_skips=0,
                   max_consecutive_batch_skips=10,local_samples=0,data_stream=stream,client_optimizer=None,
                   ds_optimizer=None,step=1,cfg={'training':{}},set_lr=lambda *a:events.append('lr_rewound'),
                   backward=lambda:events.append('BACKWARD'))
        loop=ast.While(test=ast.Constant(True),body=[inner,stop,*ast.parse('backward(); break').body],orelse=[])
        module=ast.fix_missing_locations(ast.Module(body=[loop],type_ignores=[]))
        exec(compile(module,str(source),'exec'),scope)
        self.assertEqual(events,['lr_rewound'])
        self.assertEqual(stream.summary()['unconsumed_pfs_batches'],1)
        self.assertEqual(sum(len(b['values']) for b in committed),4)

    def test_failed_bos_startup_leaves_pfs_usable(self):
        with patch('optimizations.bos_ready_stream.BosReadyDataStream',side_effect=OSError('fixture')):
            s=self.stream()
            deadline=time.monotonic()+3
            while s._bos_error is None and time.monotonic()<deadline:time.sleep(.02)
        self.assertEqual(len(self.drain(s)),20)
        self.assertEqual(s._bos_error,'OSError')

if __name__=='__main__':unittest.main()
