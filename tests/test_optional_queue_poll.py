import unittest,threading,queue
from types import SimpleNamespace
from unittest.mock import Mock
from optimizations.bos_ready_stream import _ReleasedIterator,BosNotReady
from optimizations.opportunistic_bos import OptionalBosStream
from optimizations.ready_data_stream import REQUEST_KEY
from data.sdk.async_cache import PrefetchFailure
class Raw:
 def __init__(self):self.calls=0
 def __next__(self):
  self.calls+=1
  if self.calls==1:raise RuntimeError('DataLoader timed out after 1 seconds')
  return (0,0),{'value':1},None
class Poll(unittest.TestCase):
 def owner(self,background):return SimpleNamespace(_background_poll=background,options={'mode':'pfs_backed'},training_cfg={'dataloader_timeout_seconds':-1},_dispatcher=SimpleNamespace(release=Mock()),_check_dispatcher=Mock())
 def test_background_poll_is_bounded(self):
  o=self.owner(True);raw=Raw();it=_ReleasedIterator(o,raw)
  with self.assertRaises(BosNotReady):next(it)
  self.assertEqual(raw.calls,1);o._dispatcher.release.assert_not_called()
  self.assertEqual(next(it)[1],{'value':1});o._dispatcher.release.assert_called_once_with((0,0))
 def test_frontend_cannot_receive_not_ready(self):
  with self.assertRaises(PrefetchFailure):next(_ReleasedIterator(self.owner(False),Raw()))
 def test_background_catches_not_ready_and_preserves_quota(self):
  e=SimpleNamespace(_bos_remaining=1,_stop=threading.Event(),sampler=SimpleNamespace(pfs=[0]*10),_bos_queue=queue.Queue(2),_bos_error=None,logger=Mock())
  e._bos_stream=SimpleNamespace(next_batch=Mock(side_effect=[BosNotReady(),{REQUEST_KEY:(0,3)}]))
  OptionalBosStream._produce_bos(e)
  self.assertEqual(e._bos_queue.get_nowait()[REQUEST_KEY],(0,13))
  self.assertEqual(e._bos_remaining,1);self.assertIsNone(e._bos_error)
