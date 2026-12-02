import ast,contextlib,logging,threading,time,unittest
from pathlib import Path
from types import SimpleNamespace
from data.datasets.bos_dataset import build_rows
from data.sdk.resilient import _read_block
from data.sdk.bos import BosReadError

class LargeRange(unittest.TestCase):
 def test_large_image_keeps_both_captions(self):
  row=dict(off=512,size=97599064,w=1782,h=1080,sha256='a'*64,caption='long',caption_medium='short')
  shard=dict(bucket='b',key='a.tar',tar_size=100000000,rows=[row])
  rows=build_rows([('source','digest',dict(_caption_mode='long_and_short',shards=[shard]))])
  self.assertEqual(len(rows),2)
  self.assertEqual(rows[0]['metadata']['bos']['block_size'],row['size'])
  shard['tar_size']=100
  with self.assertRaisesRegex(ValueError,'offset=512'):build_rows([('source','digest',dict(shards=[shard]))])
 def test_split_ranges(self):
  calls=[]
  def read(b,k,start,size):
   calls.append((start,size));return bytes(range(start,start+size))
  reader=SimpleNamespace(config=SimpleNamespace(max_range_bytes=4),read_range=read)
  spec=dict(bucket='b',key='k',block_offset=3,block_size=10)
  result=_read_block(reader,spec,{'connection':{'max_range_bytes':4}},time.monotonic()+10)
  self.assertEqual(result,bytes(range(3,13)))
  self.assertEqual(calls,[(3,4),(7,4),(11,2)])
 def test_short_read_rejected(self):
  reader=SimpleNamespace(read_range=lambda *args:b'x')
  with self.assertRaises(BosReadError):_read_block(reader,dict(bucket='b',key='k',block_offset=0,block_size=2),{},time.monotonic()+10)
 def test_expired_deadline(self):
  reader=SimpleNamespace(read_range=lambda *a:self.fail('expired request executed'))
  with self.assertRaises((TimeoutError,BosReadError)):_read_block(reader,dict(bucket='b',key='k',block_offset=0,block_size=2),{},time.monotonic()-1)
 def test_phase_error_not_success(self):
  tree=ast.parse(Path('scripts/train/train_giga_exp.py').read_text())
  fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_loud_phase')
  messages=[];ns=dict(contextmanager=contextlib.contextmanager,time=time,threading=threading,_blue_print=messages.append)
  exec(compile(ast.Module(body=[fn],type_ignores=[]),'phase','exec'),ns)
  with self.assertRaises(ValueError):
   with ns['_loud_phase'](0,logging.getLogger('test'),'index'):raise ValueError('bad')
  self.assertTrue(any('失败' in s for s in messages))
  self.assertFalse(any('完成' in s for s in messages))
