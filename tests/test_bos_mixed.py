import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image

from data.sdk import resilient
from data.sdk.bos import BosReadError
from data.datasets.bos_dataset import build_rows, load_sources, enabled, BosMixedTarDataset
from data.datasets.image_database import _ColumnarIndex
from data.datasets.tar_database import TarParquetDataset
from data.lmdb_dataset import GigaLMDBDataset
from data.samplers.bucket_sampler import BucketBatchSampler


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        out=io.BytesIO();Image.new('RGB',(512,384),(10,40,70)).save(out,format='PNG');self.blob=out.getvalue()
        self.row={'off':0,'size':len(self.blob),'w':512,'h':384,'caption':'test caption','sha256':hashlib.sha256(self.blob).hexdigest()}
        self.manifest={'shards':[{'bucket':'bucket','key':'test/shard.tar','rows':[self.row]}]}
        self.path=self.root/'manifest.json';self.path.write_text(json.dumps(self.manifest))
        cred=self.root/'credentials.json';cred.write_text(json.dumps({'ak':'fake-only','sk':'fake-only'}))
        self.cfg={'enabled':True,'credentials_file':str(cred),'cache_dir':str(self.root/'cache'),
                  'sources':[{'name':'test','manifest':str(self.path),'sha256':hashlib.sha256(self.path.read_bytes()).hexdigest()}]}
    def tearDown(self):self.tmp.cleanup()
    def test_manifest_integrity_and_columnar(self):
        rows=build_rows(load_sources(self.cfg));store=_ColumnarIndex.build_from_rows(rows,[])
        restored=store.row_dict(0)
        self.assertEqual(restored['image_path'],rows[0]['image_path'])
        self.assertEqual(restored['metadata'],rows[0]['metadata'])
        self.path.write_text('{}')
        with self.assertRaises(ValueError):load_sources(self.cfg)
        with self.assertRaises(ValueError):build_rows([('a','x',self.manifest),('b','y',self.manifest)])
    def test_disabled_no_import_or_source_access(self):
        self.assertFalse(enabled({'enabled':False,'sources':[{'manifest':'missing'}]}))
        cfg={'dataset_type':'tar_parquet','database_path':str(self.root),'buckets':['256_square'],
             'bos_dataset':{'enabled':False,'credentials_file':'missing','sources':[{'manifest':'missing'}]}}
        with patch.object(TarParquetDataset,'__init__',return_value=None) as init,patch('data.datasets.bos_dataset.load_sources',side_effect=AssertionError('must not load')):
            a=GigaLMDBDataset(cfg);b=GigaLMDBDataset({k:v for k,v in cfg.items() if k!='bos_dataset'})
            self.assertIs(type(a),TarParquetDataset);self.assertIs(type(b),TarParquetDataset)
            self.assertEqual(init.call_args_list[0].kwargs,init.call_args_list[1].kwargs)
    def test_same_index_sampler_when_disabled(self):
        src=self.root/'local';src.mkdir();(src/'shard.tar').write_bytes(self.blob)
        records=[dict(sample_id=i,source='local',is_edit=False,image_path=f'tar://{src}/shard/0:{len(self.blob)}',blob_off=0,blob_size=len(self.blob),width=512,height=384,caption=str(i),metadata=None) for i in range(32)]
        cfg={'dataset_type':'tar_parquet','database_path':str(self.root),'image_sources':['local'],'buckets':['256x192'],'max_upscale_ratio':1.05}
        with patch.object(TarParquetDataset,'_read_standard_parquet',return_value=records):
            a=GigaLMDBDataset(cfg,index_cache_dir=str(self.root/'idx'))
            b=GigaLMDBDataset(dict(cfg,bos_dataset={'enabled':False,'sources':[{'manifest':'missing'}]}),index_cache_dir=str(self.root/'idx'))
            c=GigaLMDBDataset(dict(cfg,bos_dataset=self.cfg),index_cache_dir=str(self.root/'mix'))
        self.assertEqual(a.index_fingerprint,b.index_fingerprint)
        self.assertNotEqual(a.index_fingerprint,c.index_fingerprint)
        self.assertEqual(list(a.records),list(b.records));self.assertEqual(len(c),33)
        for rank in range(4):
            sa=BucketBatchSampler(a.bucket_indices,2,rank=rank,world_size=4,seed=42)
            sb=BucketBatchSampler(b.bucket_indices,2,rank=rank,world_size=4,seed=42)
            self.assertEqual(list(sa),list(sb))
    def test_bos_fallback_candidate_gets_runtime(self):
        # Existing PFS candidate selection invokes _load_item directly.
        row=build_rows(load_sources(self.cfg))[0];row['bucket']='256x192'
        data=BosMixedTarDataset.__new__(BosMixedTarDataset)
        data.records=[row];data.bos_config=self.cfg;data.preprocess_style='cover'
        pixels=np.zeros((1,3,1,192,256),dtype=np.uint8)
        with patch('data.datasets.video_decode.decode_isolated',return_value=pixels) as decode:
            out=data._load_item(0,deadline=time.monotonic()+3)
            self.assertEqual(out['pixel_values'].shape,(3,1,192,256))
            self.assertIn('runtime',decode.call_args.args[0]['bos'])
            self.assertLessEqual(decode.call_args.args[1],3)

    def test_retry_policy(self):
        cfg=dict(self.cfg,max_attempts=3,backoff_base_seconds=0)
        read=unittest.mock.Mock(side_effect=[BosReadError('RangeStatus',503),BosReadError('ReadTimeoutError'),b'ok'])
        self.assertEqual(resilient.retry_read(read,cfg,time.monotonic()+1),b'ok');self.assertEqual(read.call_count,3)
        for code in (401,403,404,416):
            read=unittest.mock.Mock(side_effect=BosReadError('RangeStatus',code))
            with self.assertRaises(BosReadError):resilient.retry_read(read,cfg,time.monotonic()+1)
            self.assertEqual(read.call_count,1)
        read=unittest.mock.Mock(side_effect=BosReadError('ReadTimeoutError'))
        with self.assertRaises(BosReadError):resilient.retry_read(read,cfg,time.monotonic()+1)
        self.assertEqual(read.call_count,3)
        with self.assertRaises(BosReadError):resilient.retry_read(read,cfg,time.monotonic()-1)
        self.assertEqual(read.call_count,3)
    def test_cache_corruption_and_bounded_disk(self):
        spec=build_rows(load_sources(self.cfg))[0]['metadata']['bos'];spec['runtime']=dict(self.cfg,cache_bytes=len(self.blob)+10)
        fake=unittest.mock.Mock();fake.read_range.return_value=self.blob;fake.evidence.return_value=[]
        with patch.object(resilient,'_reader',return_value=fake):
            self.assertEqual(resilient.read_sample(spec),self.blob)
            self.assertEqual(resilient.read_sample(spec),self.blob);self.assertEqual(fake.read_range.call_count,1)
            next((self.root/'cache').glob('*.block')).write_bytes(b'bad')
            self.assertEqual(resilient.read_sample(spec),self.blob);self.assertEqual(fake.read_range.call_count,2)
            spec=dict(spec,key='test/second.tar')
            self.assertEqual(resilient.read_sample(spec),self.blob)
            self.assertLessEqual(sum(p.stat().st_size for p in (self.root/'cache').glob('*.block')),len(self.blob)+10)
    def test_source_hash_no_substitution(self):
        spec=build_rows(load_sources(self.cfg))[0]['metadata']['bos'];spec['runtime']=self.cfg
        fake=unittest.mock.Mock();fake.read_range.return_value=b'x'*len(self.blob)
        with patch.object(resilient,'_reader',return_value=fake):
            with self.assertRaises(BosReadError):resilient.read_sample(spec)
        self.assertFalse(list((self.root/'cache').glob('*.block')))
    def test_cache_publish_timeout_does_not_lose_valid_sample(self):
        spec=build_rows(load_sources(self.cfg))[0]['metadata']['bos'];spec['runtime']=self.cfg
        fake=unittest.mock.Mock();fake.read_range.return_value=self.blob;fake.evidence.return_value=[]
        with patch.object(resilient,'_reader',return_value=fake),patch.object(resilient,'_publish',side_effect=TimeoutError('cache lock')):
            self.assertEqual(resilient.read_sample(spec),self.blob)

    def test_no_global_network_mutation_when_disabled(self):
        import socket
        original=socket.getaddrinfo
        with patch.object(resilient,'_reader',side_effect=AssertionError('unexpected network')):
            self.assertFalse(enabled(None))
        self.assertIs(socket.getaddrinfo,original)

if __name__=='__main__':unittest.main()
