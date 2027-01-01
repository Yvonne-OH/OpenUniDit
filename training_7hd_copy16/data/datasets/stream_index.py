"""Bounded chunk-to-mmap index writer; meta.json is published last."""
import json,time,os,uuid
from pathlib import Path
import numpy as np

def write_stream_index(owner,fingerprint,records,edits):
 from data.datasets.image_database import _ColumnarIndex,_INDEX_FORMAT_VERSION
 final,_=owner._cache_paths(fingerprint)
 stage=final.with_name(final.name+'.building-'+uuid.uuid4().hex);stage.mkdir(parents=True)
 n=len(records)+len(edits);cols={}
 types=dict(sid=np.int64,w=np.int32,h=np.int32,src=np.uint16,stem=np.uint32,is_edit=np.bool_,kind=np.uint8,blob_off=np.int64,blob_size=np.int64,cap_off=np.int64,meta_off=np.int64,meta_kind=np.uint8)
 for k,t in types.items():cols[k]=np.lib.format.open_memmap(stage/(k+'.npy'),mode='w+',dtype=t,shape=(n+1 if k in ('cap_off','meta_off') else n,))
 sources=[];dirs=[];schemes=[];stems=[];srcmap={};stemmap={};pos=0;caplen=metalen=0;start=time.monotonic();last=start
 cols['cap_off'][0]=cols['meta_off'][0]=0
 with (stage/'captions.bin').open('wb') as caps,(stage/'metadata.bin').open('wb') as metas:
  def emit(chunk,edit):
   nonlocal pos,caplen,metalen,last
   c=_ColumnarIndex.build_from_rows([] if edit else chunk,chunk if edit else [])
   sm=[];tm=[]
   for i,name in enumerate(c.sources):
    if name not in srcmap:
     if len(sources)>=65536:raise ValueError('Too many index sources')
     srcmap[name]=len(sources);sources.append(name);dirs.append(c.source_dirs[i]);schemes.append(c.uri_schemes[i])
    sm.append(srcmap[name])
   for name in c.stems:
    if name not in stemmap:stemmap[name]=len(stems);stems.append(name)
    tm.append(stemmap[name])
   end=pos+len(chunk)
   for k in types:
    if k in ('src','stem','cap_off','meta_off'):continue
    cols[k][pos:end]=getattr(c,k)
   cols['src'][pos:end]=np.asarray(sm,dtype=np.uint16)[c.src]
   cols['stem'][pos:end]=np.asarray(tm,dtype=np.uint32)[c.stem]
   cols['cap_off'][pos+1:end+1]=c.cap_off[1:]+caplen
   cols['meta_off'][pos+1:end+1]=c.meta_off[1:]+metalen
   caps.write(c.captions.tobytes());metas.write(c.metadata.tobytes());caplen+=c.captions.size;metalen+=c.metadata.size;pos=end
   now=time.monotonic()
   if now-last>=10 or pos==n:
    rate=pos/max(now-start,.001);print(f'BOS_INDEX_WRITE samples={pos:,}/{n:,} ({100*pos/max(n,1):.2f}%) rate={rate:.0f}/s eta_s={(n-pos)/max(rate,1):.0f} text_GiB={(caplen+metalen)/2**30:.2f}',flush=True);last=now
  for edit,seq in ((False,records),(True,edits)):
   chunk=[]
   for row in seq:
    chunk.append(row)
    if len(chunk)==8192:emit(chunk,edit);chunk=[]
   if chunk:emit(chunk,edit)
  if not caplen:caps.write(b'\0')
  if not metalen:metas.write(b'\0')
 assert pos==n,(pos,n)
 for arr in cols.values():arr.flush()
 meta=dict(format_version=_INDEX_FORMAT_VERSION,fingerprint=fingerprint,created=time.time(),n_image=len(records),n_edit=len(edits),sources=sources,stems=stems,source_dirs=dirs,uri_schemes=schemes,stats=owner.read_stats)
 (stage/'meta.json').write_text(json.dumps(meta,ensure_ascii=False))
 # Never overwrite a published cache used by another process.
 if final.exists():
  if (final/'meta.json').exists():raise RuntimeError('Index already published; restart to reuse it')
  final.rmdir()
 os.rename(stage,final)
 return _ColumnarIndex.load(final,meta),True
