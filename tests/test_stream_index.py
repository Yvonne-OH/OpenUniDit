import unittest,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from data.datasets.image_database import _ColumnarIndex
from data.datasets.stream_index import write_stream_index
class Streaming(unittest.TestCase):
 def test_chunk_remap_and_roundtrip(self):
  with tempfile.TemporaryDirectory() as tmp:
   rows=[dict(sample_id=i,source='source'+str(i%3),image_path=f'bostar://bucket/root{i%3}/shard{i%7}/512:30',blob_off=512,blob_size=30,width=512,height=384,caption='caption '+str(i),metadata={'x':i}) for i in range(17003)]
   edits=[dict(rows[0],sample_id=99999)]
   owner=SimpleNamespace(read_stats={},_cache_paths=lambda f:(Path(tmp)/f,None))
   result,ok=write_stream_index(owner,'index',rows,edits);expected=_ColumnarIndex.build_from_rows(rows,edits)
   self.assertTrue(ok)
   for i in range(len(rows)+1):self.assertEqual(result.row_dict(i),expected.row_dict(i))
   for name in ('sid','w','h','src','stem','cap_off','meta_off','meta_kind'):np.testing.assert_array_equal(getattr(result,name),getattr(expected,name))
   self.assertTrue((Path(tmp)/'index/meta.json').exists())
 def test_exception_does_not_publish(self):
  class Broken:
   def __len__(self):return 10
   def __iter__(self):raise ValueError('bad input')
  with tempfile.TemporaryDirectory() as tmp:
   owner=SimpleNamespace(read_stats={},_cache_paths=lambda f:(Path(tmp)/f,None))
   with self.assertRaises(ValueError):write_stream_index(owner,'index',Broken(),[])
   self.assertFalse((Path(tmp)/'index/meta.json').exists())
