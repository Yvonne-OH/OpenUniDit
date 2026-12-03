import tempfile,time,queue,unittest
from data.sdk.async_cache import BlockPrefetcher,PrefetchFailure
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
   p=self.prefetcher(tmp,'pfs_backed','AccessDenied')
   with self.assertRaises(PrefetchFailure):p.poll()
 def test_no_arbitrary_exception_text(self):
  self.assertEqual(safe_bos_failure(ValueError('secret')), 'ValueError')
  self.assertIn('TimeoutError',safe_bos_failure(PrefetchFailure('code=TimeoutError')))
