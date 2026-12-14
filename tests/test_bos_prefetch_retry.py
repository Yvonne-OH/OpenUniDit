import tempfile,time,queue,unittest
from types import SimpleNamespace
from unittest.mock import patch
from data.sdk.async_cache import BlockPrefetcher,PrefetchFailure,ReadyDispatcher
from data.sdk.node_download import EndpointGate
from data.sdk.resilient import validate_runtime
from optimizations.bos_ready_stream import _ReleasedIterator, BosNotReady
from optimizations.opportunistic_bos import safe_bos_failure

class Retry(unittest.TestCase):
 def prefetcher(self,root,mode,code):
  p=BlockPrefetcher({'cache_dir':root,'cache_bytes':100},{'mode':mode,'max_download_rounds':3})
  p.admit((0,0),[dict(bucket='b',key='k',manifest_sha256='x',block_offset=0,block_size=10)])
  p.inflight[0]=next(iter(p.blocks));p.blocks[p.active]['attempts']=3
  p.download.results=queue.Queue();p.download.results.put((False,code,None));return p
 def test_optional_timeout_cools_and_retains_quota(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=self.prefetcher(tmp,'pfs_backed','TimeoutError');p.poll()
   self.assertIn((0,0),p.requests)
   row=next(iter(p.blocks.values()))
   self.assertGreater(row['not_before'],time.monotonic()+28)
   self.assertEqual(row['attempts'],0)
   self.assertFalse(p.ready((0,0)))
   self.assertEqual(p.stats['cooldown_rounds'],1)
 def test_fixed_mode_still_fails_at_limit(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=self.prefetcher(tmp,'fixed_quota','TimeoutError')
   with self.assertRaises(PrefetchFailure):p.poll()
 def test_permanent_failure_still_reported(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=self.prefetcher(tmp,'pfs_backed','ContentRangeMismatch')
   with self.assertRaises(PrefetchFailure):p.poll()
 def test_worker_exit_remains_retryable(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=self.prefetcher(tmp,'pfs_backed','PrefetchWorkerExit7');p.poll()
   self.assertTrue(p.requests)
   self.assertEqual(p.stats['cooldown_rounds'],1)
 def test_optional_validates_when_credentials_file_is_temporarily_missing(self):
  with tempfile.TemporaryDirectory() as tmp:
   cfg={'credentials_file':tmp+'/missing.json','async_prefetch':{'enabled':True,'mode':'pfs_backed'}}
   validate_runtime(cfg)
   cfg['async_prefetch']['mode']='fixed_quota'
   with self.assertRaisesRegex(ValueError,'credentials file'):
    validate_runtime(cfg)
 def test_node_gate_limits_recovery_to_one_probe(self):
  from pathlib import Path
  with tempfile.TemporaryDirectory() as tmp:
   gate=EndpointGate(Path(tmp))
   workers=[object() for _ in range(4)]
   for worker in workers:
    gate.finish(worker,(False,'RangeStatus',503),100.)
   self.assertEqual(gate.limit(workers,{},105.),[])
   self.assertEqual(gate.limit(workers,{},gate.retry_at),workers[:1])
   gate.started(workers[0])
   self.assertEqual(gate.limit(workers,{workers[0]},gate.retry_at),[])
   gate.finish(workers[0],(True,None,None),gate.retry_at+1)
   self.assertEqual(gate.limit(workers,{},200.),workers)
 def test_decode_watchdog_requires_dispatched_work(self):
  class TimedOut:
   def __next__(self):
    raise RuntimeError('DataLoader timed out')
  owner=SimpleNamespace(_background_poll=True, _check_dispatcher=lambda:None,
      _dispatcher=SimpleNamespace(stats={}), training_cfg={'dataloader_timeout_seconds':5})
  iterator=_ReleasedIterator(owner,TimedOut())
  with patch('optimizations.bos_ready_stream.time.monotonic',return_value=100):
   with self.assertRaises(BosNotReady):next(iterator)
  self.assertIsNone(iterator.decode_wait_started)
  owner._dispatcher.stats['bos_batches']=1
  with patch('optimizations.bos_ready_stream.time.monotonic',return_value=200):
   with self.assertRaises(BosNotReady):next(iterator)
  with patch('optimizations.bos_ready_stream.time.monotonic',return_value=206):
   with self.assertRaisesRegex(PrefetchFailure,'decoder stalled'):next(iterator)
 def test_priority_permissions_do_not_stop_dispatch(self):
  for priority in (5, 19):
   with self.subTest(priority=priority):
    ran=[]
    prefetch=SimpleNamespace(runtime={'node_download_service':True},close=lambda:None)
    dispatcher=ReadyDispatcher((),None,None,prefetch,{},1)
    dispatcher._dispatch=lambda:ran.append(True)
    with patch('data.sdk.async_cache.sys.platform','linux'), patch(
         'data.sdk.async_cache.os.getpriority',return_value=priority), patch(
         'data.sdk.async_cache.os.setpriority',side_effect=PermissionError) as set_priority:
     dispatcher._run()
    self.assertEqual(ran,[True])
    self.assertIsNone(dispatcher.error)
    self.assertEqual(set_priority.call_count,int(priority < 10))
 def test_no_arbitrary_exception_text(self):
  self.assertEqual(safe_bos_failure(ValueError('secret')), 'ValueError')
  self.assertIn('TimeoutError',safe_bos_failure(PrefetchFailure('code=TimeoutError')))
