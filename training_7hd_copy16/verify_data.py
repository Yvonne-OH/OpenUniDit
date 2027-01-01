import yaml,numpy as np,time,os,sys,json
from pathlib import Path
from data.lmdb_dataset import GigaLMDBDataset,collate_image_batch
from runtime185 import split
cfg=yaml.safe_load(Path('../configs/stage_1_5b_qwen35_9b_tar_7hd_copy6.yaml').read_text())
d=cfg['dataset']
t=time.time()
data=GigaLMDBDataset(d,seed=cfg['seed'],index_cache_dir=d['index_cache_dir'])
print('DATA READY',len(data.records),round(time.time()-t,2),flush=True)
assert len(data.records)==707589479
base=Path(cfg['fast_185']['plan']['path']).parent.parent
parts=json.loads((base/'meta.json').read_text())['parts']
assert all((Path(p['path'])/'meta.json').is_file() for p in parts)
print('PARTS',len(parts),flush=True)
for k,v in data.bucket_indices.items():
 rows=[]
 for i in v[:64]:
  r=data.records[int(i)]
  if r['image_path'].startswith('bostar://'):break
  try: rows.append(data._load_item(int(i)))
  except Exception as exc:
   print('DECODE ERROR',k,type(exc).__name__,flush=True);break
  if len(rows)==4:break
 if len(rows)==4:
  b=collate_image_batch(rows)
  name,items=split(b,(0,1),dict(cfg['fast_185'],buckets=d['buckets']))
  assert name==k and np.isfinite(b['pixel_values']).all()
  print('DECODE OK',k,b['pixel_values'].shape,len(items),flush=True)
 else: print('NO LOCAL BATCH',k,flush=True)
