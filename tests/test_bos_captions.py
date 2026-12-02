import unittest,tempfile,json,hashlib
from pathlib import Path
import pyarrow as pa,pyarrow.parquet as pq
from data.datasets.bos_dataset import build_rows,load_sources
class Captions(unittest.TestCase):
 def test_two_views_share_bytes_and_cache_but_not_ids(self):
  row=dict(off=512,size=20,w=512,h=512,sha256='a'*64,caption='same',caption_medium='same')
  m=dict(_caption_mode='long_and_short',shards=[dict(bucket='b',key='p/x.tar',rows=[row])])
  r=build_rows([('x','digest',m)])
  self.assertEqual(len(r),2);self.assertNotEqual(r[0]['sample_id'],r[1]['sample_id'])
  self.assertEqual(r[0]['metadata'],r[1]['metadata']);self.assertEqual(r[0]['image_path'],r[1]['image_path'])
  with self.assertRaises(ValueError):build_rows([('x','d',m),('y','d',m)])
 def test_missing_short_is_not_silently_dropped(self):
  row=dict(off=0,size=10,w=512,h=512,sha256='a'*64,caption='long')
  m=dict(_caption_mode='long_and_short',shards=[dict(bucket='b',key='p/x.tar',rows=[row])])
  with self.assertRaises(ValueError):build_rows([('x','d',m)])
  del m['_caption_mode'];self.assertEqual(len(build_rows([('x','d',m)])),1)
 def test_normalized_parquet_integrity(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'rows.parquet';row=dict(off=512,size=20,w=512,h=512,sha256='a'*64,caption='long',caption_medium='short')
   pq.write_table(pa.Table.from_pylist([row]),p)
   m=dict(shards=[dict(bucket='b',key='p/x.tar',rows_parquet=str(p),rows_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),images=1)])
   mf=Path(tmp)/'manifest.json';mf.write_text(json.dumps(m));cfg=dict(caption_mode='long_and_short',sources=[dict(name='x',manifest=str(mf),sha256=hashlib.sha256(mf.read_bytes()).hexdigest())])
   Path(str(mf)+'.sha256').write_text(cfg['sources'][0].pop('sha256'))
   r=build_rows(load_sources(cfg));self.assertEqual([x['caption'] for x in r],['long','short'])
   p.write_bytes(b'corrupt')
   with self.assertRaises(ValueError):build_rows(load_sources(cfg))
