from pathlib import Path
import yaml, time
from data.lmdb_dataset import GigaLMDBDataset
from data.datasets.bos_dataset import BosMixedTarDataset
orig=BosMixedTarDataset._load_index_cache
def checked(self,fp,*a,**kw):
 print('INDEX',fp,flush=True)
 assert fp=='f36754c2d512d7e38a0a77d492be10c9943ede2ecaa259522097885e872725e9', 'source fingerprint mismatch'
 obj=orig(self,fp,*a,**kw)
 assert obj is not None, 'missing index'
 return obj
BosMixedTarDataset._load_index_cache=checked
cfg=yaml.safe_load(Path('../configs/stage_1_5b_qwen35_9b_tar_7hd_copy6.yaml').read_text())
import sys,numpy as np
if '--build' in sys.argv:
 # Read three columns sequentially for this offline build only. Same native bucketing and writes.
 build=BosMixedTarDataset._build_bucket_index
 def sequential(self,store,*a,**kw):
  for k in ('w','h','is_edit','src'):
   setattr(store,k,np.load(getattr(store,k).filename,allow_pickle=False))
  return build(self,store,*a,**kw)
 BosMixedTarDataset._build_bucket_index=sequential
 save=BosMixedTarDataset._ensure_mmap_array
 def save_array(self,path,array):
  disk=save(self,path,array)
  assert path.is_file() and disk.shape==array.shape
  return array
 BosMixedTarDataset._ensure_mmap_array=save_array
else:
 def must_hit(self,d,store):
  assert self._load_runtime_cache(d,store), 'missing bucket cache'
  return True
 BosMixedTarDataset._print_distribution_table=lambda self:None
 loader=BosMixedTarDataset._load_runtime_cache
 def hit(self,*args):
  assert loader(self,*args),'missing bucket cache'
  return True
 BosMixedTarDataset._load_runtime_cache=hit
t=time.time()
data=GigaLMDBDataset(cfg['dataset'],seed=cfg['seed'],index_cache_dir=cfg['dataset']['index_cache_dir'])
print('READY',len(data.records),{k:len(v) for k,v in data.bucket_indices.items()},'seconds',time.time()-t,flush=True)
