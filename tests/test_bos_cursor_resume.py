import ast,logging,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

class Sampler:
 bos_index_fingerprint='new'
 def __len__(self):return 100

class CursorResume(unittest.TestCase):
 def setUp(self):
  tree=ast.parse(Path('scripts/train/train_giga_exp.py').read_text())
  fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='restore_data_cursor')
  ns=dict(sampler_signature=lambda s:'new',_dist_rank=lambda:0,checkpoint_distributed=lambda:False)
  exec(compile(ast.Module(body=[fn],type_ignores=[]),'cursor','exec'),ns)
  self.restore=ns['restore_data_cursor'];self.log=logging.getLogger('cursor-test')
 def test_default_strict(self):
  with self.assertRaises(ValueError):self.restore(SimpleNamespace(),Sampler(),22,1,self.log)
 def test_step_fallback_missing(self):
  e=SimpleNamespace(giga_ready_resume_state={'old':True})
  self.assertEqual(self.restore(e,Sampler(),220,2,self.log,'step'),(4,40))
  self.assertIsNone(e.giga_ready_resume_state)
  self.assertIsNone(e.giga_data_cursor)
 def test_incompatible_v2(self):
  e=SimpleNamespace(giga_data_cursor={'version':2},giga_ready_pipeline_enabled=True)
  with patch('optimizations.ready_data_stream.select_data_state',return_value=None):
   self.assertEqual(self.restore(e,Sampler(),22,1,self.log,'step'),(0,22))
  self.assertIsNone(e.giga_data_cursor)
 def test_compatible_v2_wins(self):
  e=SimpleNamespace(giga_data_cursor={'version':2},giga_ready_pipeline_enabled=True)
  saved={'epoch':1,'batch_offset':9,'consumed_ranges':[[12,14]]}
  with patch('optimizations.ready_data_stream.select_data_state',return_value=saved):
   self.assertEqual(self.restore(e,Sampler(),22,1,self.log,'step'),(1,9))
  self.assertEqual(e.giga_ready_resume_state,saved)
 def test_compatible_legacy_wins(self):
  e=SimpleNamespace(giga_data_cursor={'sampler_signature':'new','epoch':1,'batch_offset':7})
  self.assertEqual(self.restore(e,Sampler(),22,1,self.log,'step'),(1,7))
 def test_finite_lane_projection(self):
  from optimizations.opportunistic_bos import _lane_state
  state={'epoch':0,'batch_offset':7,'consumed_ranges':[]}
  pfs,left_pfs=_lane_state(state,0,5,1,'pfs')
  bos,left_bos=_lane_state(state,5,10,1,'bos')
  self.assertEqual(left_pfs,0)
  self.assertEqual(left_bos,8)
  self.assertEqual(bos['batch_offset'],2)
