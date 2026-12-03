import unittest,logging,queue
from types import SimpleNamespace as NS
from unittest.mock import Mock
from optimizations.data_step_info import DataStepInfo,buffer_state
class DataInfo(unittest.TestCase):
 def stream(self):
  self.download={};self.stats={'reserved_bytes':2**20,'ready_blocks':1,'pending_batches':2}
  pref=NS(stats=self.download,limit=4*2**20,active=None)
  return NS(optional_bos=True,_bos_queue=queue.Queue(2),_bos_pending=None,_bos_error=None,
            _pfs_remaining=10,_bos_remaining=20,_pfs_stream=NS(_warm_buffer=[1],iterator=NS(_tasks_outstanding=4)),
            _bos_stream=NS(_dispatcher=NS(stats=self.stats,prefetcher=pref)))
 def test_real_window_counts_and_buffer(self):
  s=self.stream();s._bos_queue.put('decoded');logger=Mock();timer=iter([10.,12.]);info=DataStepInfo({'enabled':True},3,logger,s,lambda:next(timer));info.begin()
  self.download['completed_block_bytes']=2*2**20
  batch={'pixel_values':[1,2,3],'image_paths':['tar://p/s/512:1048576','bostar://b/s/512:1048576','bostar://b/s/512:1048576']}
  # Two captions share one image; both must count as training samples.
  out=info.end(5,[(batch,None)])
  self.assertEqual(out['pfs_samples_s'],.5);self.assertEqual(out['bos_samples_s'],1.)
  self.assertEqual(out['bos_logical_mib_s'],1.);self.assertEqual(out['bos_cache_fill_mib_s'],1.)
  self.assertEqual(out['bos_decoded_queue_batches'],1);self.assertEqual(out['bos_cache_capacity_mib'],4.)
  self.assertIsNone(out['pfs_worker_queue_batches_approx']);self.assertEqual(out['rank'],3)
  self.assertIn('DATA_IO',logger.info.call_args.args[0])
 def test_disabled_does_not_read_queue_or_clock(self):
  info=DataStepInfo({'enabled':False},0,Mock(),object(),Mock(side_effect=AssertionError('clock touched')))
  info.begin();self.assertIsNone(info.end(1,[]))
 def test_fault_and_unsupported_byte_paths_are_explicit(self):
  s=self.stream();s._bos_error='PrefetchFailure';logger=Mock();timer=iter([0.,2.])
  i=DataStepInfo({'enabled':True},0,logger,s,lambda:next(timer));i.begin()
  out=i.end(1,[({'pixel_values':[1,2],'image_paths':['lmdb://x/y/1:0',None]},None)])
  self.assertIsNone(out['pfs_logical_mib_s']);self.assertEqual(out['unknown_source_samples'],1)
  self.assertEqual(out['bos_background_error'],'PrefetchFailure')
 def test_every_step_independent_of_other_monitoring(self):
  s=self.stream();logger=Mock();clock=iter([0.,1.,2.,3.]);i=DataStepInfo({'enabled':True},0,logger,s,lambda:next(clock))
  for step in [1,2]:i.begin();i.end(step,[])
  self.assertEqual(sum(c.args[0].startswith('DATA_IO step') for c in logger.info.call_args_list),2)

 def test_slow_step_reports_fetch_and_phases_without_gpu_wait(self):
  logger=Mock();clock=iter([10.,17.]);info=DataStepInfo({'enabled':True},3,logger,self.stream(),lambda:next(clock))
  info.begin()
  info.record_fetch(1.5, .25)
  with info.phase('dit_forward'):
   pass
  pending=Mock()
  pending.query.return_value=False
  info._phase_events.append(('backward', Mock(), pending))
  info.end(42, [])
  self.assertTrue(logger.info.call_args.args[0].startswith('SLOW_STEP'))
  import json
  out=json.loads(logger.info.call_args.args[-1])
  self.assertEqual(out['fetch_read_s'], .25)
  self.assertEqual(out['fetch_sync_s'], 1.25)
  self.assertIn('dit_forward', out['cpu_ms'])
  self.assertEqual(out['gpu_events_pending'], {'backward': 1})
  pending.synchronize.assert_not_called()
