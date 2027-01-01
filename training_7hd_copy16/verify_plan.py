from pathlib import Path
import numpy as np, yaml, json, time, itertools
from cached185 import CachedSampler
from optimizations.data_cursor_start import configure_data_cursor_start, dataset_max_steps
from optimizations.ready_data_stream import ConsumptionCursor,_TaggedSampler
from types import SimpleNamespace
cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/'configs/stage_1_5b_qwen35_9b_tar_7hd_copy6.yaml').read_text())
ds=cfg['dataset']
plan=cfg['fast_185']['plan']
folder=Path(plan['path'])
root=folder.parent
names=ds['buckets']
off=np.load(root/'bucket_off.npy')
vals=np.load(root/'bucket_vals.npy',mmap_mode='r')
pools={k:vals[a:b] for k,a,b in zip(names,off,off[1:])}
row=np.load(root/'row_bucket.npy')
def sampler(rank,world):
 s=CachedSampler(pools,plan=plan,batch_size=4,bucket_batch_sizes=dict.fromkeys(pools,4),
                 rank=rank,world_size=world,seed=cfg['seed'],weights=ds['bucket_sampling_weights'],drop_last=True)
 s.configure_tar_locality(dict(version=1,block_samples=128,activation_epoch=0,activation_batch=0),lambda idx:None)
 return s
deadline=time.monotonic()+600
while not (folder/'plan.json').is_file():
 if time.monotonic()>deadline:raise TimeoutError
 time.sleep(3)
s=sampler(0,256)
assert len(s)==plan['updates']
e=SimpleNamespace()
assert configure_data_cursor_start(e,cfg['training'],0)==0 and e.giga_data_cursor is None
assert dataset_max_steps(len(s),cfg['training']['max_epochs'],1,0)==plan['updates']
assert sum(s.quotas.values())==len(s)
print('PLAN',s.quotas,flush=True)
# Validate every scheduled index for all ranks, including eligibility and uniqueness.
used=np.zeros(len(row),np.bool_)
records=[]
for i,k in enumerate(names):
 n=s.quotas[k]*1024
 part=s.pools[k][:n]
 assert part.min()>=0 and part.max()<len(row)
 assert (row[part]==i).all()
 used[part]=True
 records.append(dict(bucket=k,available=len(pools[k]),steps=s.quotas[k],images=n,percent=round(s.quotas[k]*100/len(s),6)))
assert used.sum()==len(s)*1024
print('UNIQUE',int(used.sum()),flush=True)
for world in [240,248,256]:
 a=sampler(0,world); b=sampler(world-1,world)
 assert a.order==b.order and sum(a.quotas.values())==len(a)
 for pos in (0,1999,2000,len(a)-2):
  a.set_start_batch(pos)
  b.set_start_batch(pos)
  x,y=next(iter(a)),next(iter(b))
  assert len(set(x+y))==8 and all(row[j]==names.index(a.order[pos]) for j in x+y)
  tag=next(iter(_TaggedSampler(a,ConsumptionCursor(0,len(a),pos))))
  assert tag==[(0,pos,j) for j in x]
  it=iter(a);next(it);z=next(it)
  a.set_start_batch(pos+1)
  assert z==next(iter(a))
 print('RESUME TEST',world,len(a),flush=True)
s.set_start_batch(0)
rank0=list(s)
assert len(rank0)==len(s)
for rank in (1,17,128,255):
 p=sampler(rank,256)
 assert p.order==s.order
 for pos,(x,y) in enumerate(zip(rank0,p,strict=True)):
  assert len(set(x+y))==8 and row[y[0]]==names.index(s.order[pos])
print('RANK SLICES OK',flush=True)
doc=dict(world_size=256,request_per_rank=4,total_updates=len(s),total_records=int(used.sum()),plan_id=s.plan_id,inventory=records)
Path('sampling_verified.json').write_text(json.dumps(doc,indent=2))
