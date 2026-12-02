import json,hashlib,io,time,threading,concurrent.futures,os
from pathlib import Path
import yaml,pyarrow as pa,pyarrow.parquet as pq
from data.sdk.bos import BosReader
ROOT=Path('/home/jovyan/pfs/users/zhanqian.wu/exp/giga_exp_image/bos_manifests/expanded_20261202');ROOT.mkdir(exist_ok=True);(ROOT/'rows').mkdir(exist_ok=True)
repo=Path('/home/jovyan/pfs/users/zhanqian.wu/code/model_exp');cfg=yaml.safe_load((repo/'configs/stage_1_5b_qwen35_9b_tar.yaml').read_text());cred=cfg['dataset']['bos_dataset']['credentials_file'];bucket='giga-video-pretrain-dataset'
inv=json.load(open('/tmp/bos-structure-inventory.json'));tasks=[];groups={};local=threading.local()
for g in inv:
 if not g['path'].startswith('fixed4096/'):continue
 name='center_'+g['path'].strip('/').replace('/','_');groups[name]=[];objects={x['key']:x for x in g['objects']}
 for o in g['objects']:
  if o['key'].endswith('.tar'):
   key=o['key'];pk=key.rsplit('/',1)[0]+'/parquet/'+key.rsplit('/',1)[1][:-4]+'.parquet'
   assert pk in objects
   tasks.append((name,key,o['size'],pk,objects[pk]['size'],None))
for source in cfg['dataset']['bos_dataset']['sources']:
 name=source['name'];groups[name]=[]
 for s in json.load(open(source['manifest']))['shards']:
  key=s['key'];pk=key.rsplit('/',1)[0]+'/parquet/'+key.rsplit('/',1)[1][:-4]+'.parquet'
  tasks.append((name,key,None,pk,None,{r['off'] for r in s['rows']}))
def work(t):
 name,key,tsize,pk,psize,allowed=t;ident=hashlib.sha256((name+key).encode()).hexdigest();out=ROOT/'rows'/(ident+'.parquet');receipt=out.with_suffix('.json')
 if receipt.exists():return name,json.loads(receipt.read_text())
 if not hasattr(local,'r'):local.r=BosReader(cred)
 r=local.r
 for attempt in range(4):
  try:
   n=psize or r.size(bucket,pk);blob=r.read_range(bucket,pk,0,n);table=pq.read_table(io.BytesIO(blob));size=tsize or r.size(bucket,key);rows=[]
   for a in table.to_pylist():
    ims=a.get('images');ims=json.loads(ims) if isinstance(ims,str) else ims
    assert isinstance(ims,list) and len(ims)==1,'expected one image'
    im=ims[0];off=int(im['off']);length=int(im['size'])
    if allowed is not None and off not in allowed:continue
    assert im['shard']==key.rsplit('/',1)[1] and off>=0 and length>0 and off+length<=size,'invalid tar reference'
    meta=a.get('metadata_json') or {};meta=json.loads(meta) if isinstance(meta,str) else meta
    long=a.get('caption');short=a.get('caption_medium') or meta.get('caption_medium') or meta.get('caption_short')
    assert isinstance(long,str) and long.strip() and isinstance(short,str) and short.strip(),'missing caption'
    sha=a.get('sha256');assert isinstance(sha,str) and len(sha)==64 and int(sha,16)>=0
    w=int(a['w']);h=int(a['h']);assert min(w,h)>0
    rows.append(dict(off=off,size=length,w=w,h=h,sha256=sha,caption=long.strip(),caption_medium=short.strip()))
   assert rows and (allowed is None or {a['off'] for a in rows}==allowed)
   assert len({a['off'] for a in rows})==len(rows),'duplicate image offset'
   pq.write_table(pa.Table.from_pylist(rows),str(out)+'.tmp',compression='zstd');os.replace(str(out)+'.tmp',out)
   result=dict(bucket=bucket,key=key,tar_size=size,rows_parquet=str(out),rows_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),images=len(rows),samples=2*len(rows),source_parquet=pk,source_parquet_sha256=hashlib.sha256(blob).hexdigest())
   receipt.write_text(json.dumps(result));return name,result
  except Exception as e:
   if attempt==3:raise RuntimeError(name+' '+key+' '+type(e).__name__) from None
   time.sleep(2**attempt)
errors=[];start=time.time()
with concurrent.futures.ProcessPoolExecutor(max_workers=128) as pool:
 futures={pool.submit(work,t):t for t in tasks}
 for i,f in enumerate(concurrent.futures.as_completed(futures),1):
  try:name,result=f.result();groups[name].append(result)
  except Exception as e:errors.append(str(e))
  if i%100==0:print(json.dumps(dict(done=i,total=len(tasks),errors=len(errors),seconds=round(time.time()-start))),flush=True)
(ROOT/'errors.json').write_text(json.dumps(errors,indent=2));sources=[]
if errors:raise RuntimeError(f'{len(errors)} shards failed; no config publication')
for name,shards in groups.items():
 manifest=dict(version=2,caption_mode='long_and_short',shards=sorted(shards,key=lambda x:x['key']))
 raw=json.dumps(manifest,ensure_ascii=False).encode();sha=hashlib.sha256(raw).hexdigest();p=ROOT/(name+'-'+sha[:12]+'.json');p.write_bytes(raw);sources.append(dict(name=name,manifest=str(p),sha256=sha))
(ROOT/'sources.json').write_text(json.dumps(sources,indent=2));print('COMPLETE',json.dumps({n:sum(s['images'] for s in ss) for n,ss in groups.items()}),flush=True)
