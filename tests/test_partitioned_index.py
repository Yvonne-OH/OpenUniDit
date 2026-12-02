import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from data.datasets.image_database import _ColumnarIndex
from data.datasets.bos_dataset import build_rows
from data.datasets.partitioned_index import compose, _prepare_part, load_part

class Partitioned(unittest.TestCase):
    def fixture(self):
        rows = [dict(off=i*100,size=50,w=512,h=384,sha256='a'*64,
                     caption='long '+str(i),caption_medium='short '+str(i)) for i in range(7)]
        manifest = {'_caption_mode':'long_and_short', 'shards':[
            dict(bucket='bucket',key='root/shard.tar',rows=rows)]}
        return ('source','digest',manifest)

    def test_composite_rows_columns_and_edit_suffix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            bos=build_rows([self.fixture()])
            pfs=[dict(sample_id=i,source='pfs',image_path=f'tar://data/a/s{i}/100:40',
                      blob_off=100,blob_size=40,width=640,height=480,caption='中文'+str(i),metadata={'i':i}) for i in range(11)]
            edits=[dict(pfs[0],sample_id=200,source='edit_only',image_path='tar://edit/data/edit_shard/100:40')]
            base=_ColumnarIndex.build_from_rows(pfs,edits)
            (root/'pfs').mkdir();base.save(root/'pfs','base',0,{})
            path,meta,hit=_prepare_part((str(root/'parts'),'bos',self.fixture(),{}))
            self.assertFalse(hit)
            parts=[dict(path=str(root/'pfs'),start=0,stop=len(pfs)),
                   dict(path=path,start=0,stop=len(bos)),
                   dict(path=str(root/'pfs'),start=len(pfs),stop=len(base))]
            got=compose(root/'combined','combined',parts,len(pfs)+len(bos),1,{})
            expected=_ColumnarIndex.build_from_rows(pfs+bos,edits)
            for i in range(len(expected)):
                self.assertEqual(got.row_dict(i,'512x384'),expected.row_dict(i,'512x384'))
            for col in ('sid','w','h','src','stem','is_edit','kind','blob_off','blob_size','meta_kind'):
                np.testing.assert_array_equal(getattr(got,col),getattr(expected,col))
            # Public loader dispatch, random access, no copied text files.
            loaded=load_part(root/'combined')
            self.assertEqual(loaded.row_dict(12),expected.row_dict(12))
            self.assertFalse((root/'combined/captions.bin').exists())
            with self.assertRaises(IndexError):loaded.row_dict(len(loaded))
            with patch('data.datasets.bos_dataset.build_rows',side_effect=AssertionError('must reuse')):
                self.assertTrue(_prepare_part((str(root/'parts'),'bos',self.fixture(),{}))[2])

    def test_failed_partition_not_published_and_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            broken=copy.deepcopy(self.fixture());broken[2]['shards'][0]['rows'][2]['caption_medium']=''
            with self.assertRaises(ValueError):_prepare_part((tmp,'key',broken,{}))
            self.assertFalse((Path(tmp)/'key/meta.json').exists())
            _,meta,hit=_prepare_part((tmp,'key',self.fixture(),{}))
            self.assertEqual(meta['n_image'],14)
            self.assertFalse(hit)

    def test_lru_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            parts=[]
            for i in range(11):
                path,meta,_=_prepare_part((tmp,str(i),self.fixture(),{}))
                parts.append(dict(path=path,start=0,stop=meta['n_image']))
            got=compose(Path(tmp)/'all','all',parts,154,0,{})
            for i in range(0,154,14):got.row_dict(i)
            self.assertEqual(len(got._opened),8)
            self.assertEqual(got.row_dict(0)['caption'],'long 0')


class _Owner:
    def __init__(self, root):
        self.index_cache_dir=Path(root)
        self.bos_sources=[Partitioned().fixture()]
        self.bos_config={'index_workers':1}
        self.read_stats={}
    def _index_fingerprint(self,*args):
        return 'pfs' if getattr(self,'_pfs_only',False) else 'mixed'
    def _cache_paths(self,fp):return self.index_cache_dir/fp,None
    def _load_index_cache(self,fp,allow_fresh=False):
        path=self.index_cache_dir/fp
        if not (path/'meta.json').exists():return None
        meta=json.loads((path/'meta.json').read_text())
        return {'store':load_part(path),'stats':meta['stats']}

def _cached_base(owner,*args):
    assert owner._pfs_only
    owner.index_fingerprint='pfs';owner.read_stats={}
    return load_part(owner.index_cache_dir/'pfs')

def _distributed_worker(rank,root,init):
    import torch.distributed as dist
    from data.datasets.partitioned_index import load_partitioned_dataset
    from data.datasets.tar_database import TarParquetDataset
    dist.init_process_group('gloo',init_method=init,rank=rank,world_size=2)
    try:
        with patch.object(TarParquetDataset,'_load_or_read_records',_cached_base):
            result=load_partitioned_dataset(_Owner(root),(True,False,None,None,None))
        assert len(result)==15
        assert result.row_dict(1)['caption']=='long 0'
        assert result.row_dict(2)['caption']=='short 0'
        dist.barrier()
        # The second startup must not enter PFS preparation at all.
        with patch.object(TarParquetDataset,'_load_or_read_records',side_effect=AssertionError('cache miss')):
            result=load_partitioned_dataset(_Owner(root),(True,False,None,None,None))
        assert result.row_dict(14)['caption']=='short 6'
    finally:dist.destroy_process_group()

class DistributedPartitioned(unittest.TestCase):
    def test_two_ranks_build_then_cache_hit(self):
        import torch.multiprocessing as mp
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'pfs';path.mkdir()
            row=dict(sample_id=42,source='pfs',image_path='tar://local/data/s/10:20',
                     width=512,height=512,blob_off=10,blob_size=20,caption='pfs')
            _ColumnarIndex.build_from_rows([row],[]).save(path,'pfs',0,{})
            mp.spawn(_distributed_worker,args=(tmp,'file://'+tmp+'/rendezvous'),nprocs=2,join=True)

if __name__=='__main__':unittest.main()
