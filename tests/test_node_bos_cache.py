import hashlib,tempfile,time,multiprocessing as mp,unittest
import fcntl
import os
from pathlib import Path
from unittest.mock import patch
from data.sdk.node_cache import NodeCache
from data.sdk.async_cache import new_cache,remove_cache
from data.sdk.node_download import _reclaim_stopped_caches
from data.sdk.resilient import block_key

BLOB=b'hello world'
def spec(owner,root,key='a',size=11):
 return dict(bucket='b',key=key,manifest_sha256='m',block_offset=0,block_size=size,offset=0,size=size,sha256=hashlib.sha256(BLOB).hexdigest(),runtime=dict(cache_dir=str(owner),node_cache_dir=str(root/'shared'),node_cache_bytes=11,concurrency_per_node=2))
def worker(s,output):
 try:output.put(NodeCache(s['runtime']).read_and_pin(s,time.monotonic()+10))
 except Exception as e:output.put(type(e).__name__)
class NodeTests(unittest.TestCase):
 def test_process_dedup_pin_budget_release(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);owners=[new_cache(root,i) for i in range(3)]
   ctx=mp.get_context('fork');calls=ctx.Value('i',0);q=ctx.Queue()
   class Reader:
    def read_range(self,*args):
     with calls.get_lock():calls.value+=1
     time.sleep(.1);return BLOB
   specs=[spec(o,root) for o,fd in owners];node=NodeCache(specs[0]['runtime']);key=block_key(specs[0])
   try:
    for s in specs:self.assertTrue(node.reserve(s['runtime']['cache_dir'],{key:11}))
    self.assertFalse(node.reserve(owners[0][0],{'other':1}))
    with patch('data.sdk.node_cache._reader',return_value=Reader()):
     ps=[ctx.Process(target=worker,args=(s,q)) for s in specs]
     for p in ps:p.start()
     for p in ps:p.join(10);self.assertEqual(p.exitcode,0)
    self.assertEqual([q.get(timeout=1) for _ in ps],[BLOB]*3)
    self.assertEqual(calls.value,1)
    shared=node.root/(key+'.block');self.assertEqual(shared.stat().st_nlink,4)
    node.release(owners[0][0],[key]);self.assertEqual((owners[1][0]/shared.name).read_bytes(),BLOB)
    self.assertFalse(node.reserve(owners[0][0],{'other':11}))
    for owner,fd in owners[1:]:node.release(owner,[key])
    self.assertTrue(node.reserve(owners[0][0],{'other':11}))
   finally:
    for owner,fd in owners:remove_cache(owner,fd)

 def test_reclaim_preserves_recent_reserved_and_pinned_blocks(self):
  with tempfile.TemporaryDirectory() as tmp:
   root = Path(tmp)
   owner, fd = new_cache(root, 0)
   cache = NodeCache(spec(owner, root)['runtime'])
   try:
    released, reserved, pinned = (cache.root / f'{key}.block' for key in ('released', 'reserved', 'pinned'))
    for path in (released, reserved, pinned):
     path.write_bytes(BLOB)
    os.link(pinned, owner / pinned.name)
    self.assertTrue(cache.reserve(owner, {reserved.stem: len(BLOB)}))
    cache.reclaim_unused(idle_seconds=30.)
    self.assertTrue(released.exists())

    with patch('data.sdk.node_cache.time.time', return_value=time.time() + 60):
     cache.reclaim_unused(idle_seconds=30.)
    self.assertFalse(released.exists())
    self.assertTrue(reserved.exists())
    self.assertTrue(pinned.exists())

    cache.release(owner, [reserved.stem, pinned.stem])
    cache.reclaim_unused(idle_seconds=0.)
    self.assertFalse(reserved.exists())
    self.assertFalse(pinned.exists())
   finally:
    remove_cache(owner, fd)

 def test_reclaim_only_removes_staging_for_dead_workers(self):
  with tempfile.TemporaryDirectory() as tmp:
   root = Path(tmp)
   cache = NodeCache(spec(root, root)['runtime'])
   discarded = cache.root / ('a' * 64 + '.tmp-123')
   active = cache.root / ('b' * 64 + f'.tmp-{os.getpid()}')
   for path in (discarded, active):
    path.write_bytes(BLOB)

   def probe(pid, signal):
    if pid == 123:
     raise ProcessLookupError()

   with patch('data.sdk.node_cache.os.kill', side_effect=probe):
    cache.reclaim_unused(idle_seconds=0.)
   self.assertFalse(discarded.exists())
   self.assertTrue(active.exists())

 def test_reclaim_stopped_cache_skips_live_scheduler_and_owner(self):
  with tempfile.TemporaryDirectory() as tmp:
   base = Path(tmp)
   previous = base / 'node-download-previous'
   current = base / 'node-download-current'
   shared = previous / 'shared-v1'
   shared.mkdir(parents=True, mode=0o700)
   block = shared / 'payload.block'
   block.write_bytes(BLOB)
   plan = previous / 'plan-index'
   plan.write_bytes(b'index')
   with (previous / 'scheduler.lock').open('wb') as marker:
    fcntl.flock(marker, fcntl.LOCK_EX)
    _reclaim_stopped_caches(current)
    self.assertTrue(block.exists())
    fcntl.flock(marker, fcntl.LOCK_UN)
   owner, fd = new_cache(previous, 0)
   try:
    _reclaim_stopped_caches(current)
    self.assertTrue(block.exists())
   finally:
    remove_cache(owner, fd)

   _reclaim_stopped_caches(current)
   self.assertFalse(block.exists())
   self.assertEqual(plan.read_bytes(), b'index')

 def test_atomic_batch_reservation(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);owner,fd=new_cache(root,0);n=NodeCache(spec(owner,root)['runtime'])
   try:
    self.assertFalse(n.reserve(owner,{'x':6,'y':6}))
    self.assertFalse((owner/'node-reservations.json').exists())
   finally:remove_cache(owner,fd)
