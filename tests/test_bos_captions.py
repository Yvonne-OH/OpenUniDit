import unittest,tempfile,json,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock, call, patch
import numpy as np
import pyarrow as pa,pyarrow.parquet as pq
from data.datasets.bos_dataset import BosMixedTarDataset, _BosRows, _stable_bucket_csr, build_rows, load_sources
from data.datasets.tar_database import TarParquetDataset


class RuntimeBuckets(unittest.TestCase):
    def test_stable_grouping_matches_original_across_chunks(self):
        rng = np.random.default_rng(7)
        ids = rng.integers(0, 6, size=2**20 + 113, dtype=np.int32)
        progress = Mock()
        offsets, values = _stable_bucket_csr(ids, 12, progress)
        np.testing.assert_array_equal(values, np.argsort(ids, kind="stable").astype(np.int32))
        np.testing.assert_array_equal(offsets, [0, *np.cumsum(np.bincount(ids, minlength=12))])
        self.assertEqual(progress.method_calls, [
            call.set_postfix_str("计数", refresh=False),
            call.update(2**20), call.update(113),
            call.set_postfix_str("稳定分组", refresh=False),
            call.update(2**20), call.update(113),
        ])

    def test_concurrent_bos_cache_miss_has_one_builder(self):
        barrier = Barrier(4)
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Path(tmp) / "runtime"
            done = runtime / "done.json"
            calls = []

            def build(dataset, *_):
                calls.append(1)
                done.write_text("{}", encoding="utf-8")

            def load(index):
                dataset = BosMixedTarDataset.__new__(BosMixedTarDataset)
                dataset._runtime_cache_dir = lambda *_: runtime
                dataset._load_runtime_cache = lambda *_: done.is_file()
                barrier.wait(timeout=5)
                dataset._build_bucket_index(None, None, None, None)

            with patch.object(TarParquetDataset, "_build_bucket_index", build), ThreadPoolExecutor(4) as pool:
                list(pool.map(load, range(4)))
            self.assertEqual(calls, [1])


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

 def test_long_and_structured_preserves_json_and_requires_both_views(self):
  with tempfile.TemporaryDirectory() as tmp:
   path = Path(tmp) / 'world.json'
   structured = '{"scene":"三维", "labels":["起点","终点"]}'
   image = dict(off=512, size=20, w=512, h=512, sha256='b'*64,
                caption='A route map', caption_medium='unused', caption_structured=structured)
   path.write_text(json.dumps(dict(shards=[dict(bucket='b', key='world/x.tar', rows=[image])])))
   cfg = dict(caption_mode='long_and_short', sources=[
       dict(name='world', manifest=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            caption_mode='long_and_structured')])
   sources = load_sources(cfg)
   rows = _BosRows(SimpleNamespace(bos_sources=sources, bos_config=cfg, read_stats={}))
   self.assertEqual(len(rows), 2)
   a, b = list(rows)
   self.assertEqual([a['caption'], b['caption']], [image['caption'], structured])
   self.assertEqual(a['image_path'], b['image_path'])
   self.assertNotEqual(a['sample_id'], b['sample_id'])
   del sources[0][2]['shards'][0]['rows'][0]['caption_structured']
   with self.assertRaisesRegex(ValueError, 'caption_structured'):
    build_rows(sources)

 def test_multilingual_source_override_counts_three_views(self):
  with tempfile.TemporaryDirectory() as tmp:
   path = Path(tmp) / 'text.json'
   image = dict(off=512, size=20, w=512, h=512, sha256='a'*64)
   image.update(caption='English', caption_zh='中文', caption_native='中文')
   manifest = dict(shards=[dict(bucket='b', key='p/text.tar', rows=[image])])
   path.write_text(json.dumps(manifest))
   Path(str(path) + '.sha256').write_text(hashlib.sha256(path.read_bytes()).hexdigest())
   cfg = dict(caption_mode='long_and_short', sources=[
       dict(name='text', manifest=str(path), caption_mode='multilingual'),
   ])
   owner = SimpleNamespace(bos_sources=load_sources(cfg), bos_config=cfg, read_stats={})
   rows = _BosRows(owner)
   self.assertEqual(len(rows), 3)
   samples = list(rows)
   self.assertEqual([sample['caption'] for sample in samples], ['English', '中文', '中文'])
   self.assertEqual(len({sample['sample_id'] for sample in samples}), 3)
   self.assertEqual(len({sample['image_path'] for sample in samples}), 1)
   self.assertEqual(samples[0]['metadata'], samples[2]['metadata'])

 def test_batch_selection_keeps_full_catalog_identity_and_filters_subsets(self):
  with tempfile.TemporaryDirectory() as tmp:
   root = Path(tmp)
   def write_checked(name, data):
    file = root / name
    raw = json.dumps(data).encode()
    file.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    file.with_name(file.name + '.sha256').write_text(digest)
    return digest

   first = dict(key='vendor/shard-a.tar', bucket='b')
   second = dict(key='vendor/shard-b.tar', bucket='b')
   digest = write_checked('manifest.json', dict(shards=[first,second]))
   write_checked('catalog.json', dict(
       manifest='manifest.json', manifest_sha256=digest, parts={
           'legacy/part-010': dict(tar_keys=[first['key']]),
           'current/part-015': dict(tar_keys=[second['key']]),
           'current/part-016': dict(tar_keys=[first['key']]),
       }))
   selected = root / 'selection.yaml'
   cfg = dict(sources=[dict(name='vendor', batch_selection=str(selected))])
   selected.write_text('catalog: catalog.json\nparts: [current/part-015, legacy/part-010, current/part-016]\n')
   _, got_digest, manifest = load_sources(cfg)[0]
   self.assertEqual(got_digest,digest)
   self.assertEqual(manifest['shards'],[first,second])
   selected.write_text('catalog: catalog.json\nparts: [current/part-015]\n')
   _, got_digest, manifest = load_sources(cfg)[0]
   self.assertNotEqual(got_digest,digest)
   self.assertEqual(manifest['shards'],[second])
   selected.write_text('catalog: catalog.json\nparts: [other/part-000]\n')
   with self.assertRaisesRegex(ValueError,'Unknown BOS batch'):
    load_sources(cfg)

 def test_disabled_source_is_not_opened(self):
  with tempfile.TemporaryDirectory() as tmp:
   path = Path(tmp) / 'manifest.json'
   path.write_text(json.dumps(dict(shards=[dict(key='a.tar')])))
   active = dict(name='active', manifest=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
   disabled = dict(name='disabled', enabled=False, batch_selection=str(Path(tmp) / 'missing.yaml'))
   self.assertEqual([entry[0] for entry in load_sources(dict(sources=[disabled,active]))], ['active'])
   with self.assertRaisesRegex(ValueError,'No active BOS sources'):
    load_sources(dict(sources=[disabled]))
