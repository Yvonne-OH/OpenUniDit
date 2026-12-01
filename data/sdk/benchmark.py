"""Read-only real TAR/caption supply benchmark: image GET vs coalesced blocks.

All images are fetched from BOS for each request; no image disk cache. Metadata
is cached once. Every image is SHA-256 checked, decoded, cover-resized and
normalized. Report sustained rates including drain, request tails and errors.
This single-host benchmark is not a multi-host shared-egress acceptance test.
"""
import argparse,concurrent.futures,hashlib,io,json,math,multiprocessing,os,random,socket,time
from pathlib import Path
import numpy as np
from PIL import Image
from .bos import BosConfig,client,error_record,fetch,parse_uri

def prepare(a):
    c=client(a.credentials, BosConfig.from_json(a.bos_config) if a.bos_config else None);shards=[];total=0
    for line in Path(a.shards).read_text().splitlines():
        if not line.strip():continue
        bucket,key=parse_uri(line.split()[0]);base=key[:-4]
        meta=c.get_object_meta_data(bucket,base+'.meta.jsonl')
        size=int(meta.metadata.content_length)
        if size>64*2**20:raise ValueError('Metadata object exceeds bounded preparation limit')
        raw=fetch(c,bucket,base+'.meta.jsonl',0,size)
        idx_size=int(c.get_object_meta_data(bucket,base+'.idx').metadata.content_length)
        if idx_size>64*2**20:raise ValueError('Index object exceeds bounded preparation limit')
        index={r['id']:r for r in (json.loads(l) for l in fetch(c,bucket,base+'.idx',0,idx_size).splitlines() if l)}
        rows=[]
        for line in raw.splitlines():
            row=json.loads(line);images=row.get('images',[])
            if isinstance(images,str):images=json.loads(images)
            if not images:continue
            im=images[0];entry=index.get(im['id'])
            if entry is None:continue
            assert (int(entry['off']),int(entry['size']))==(int(im['off']),int(im['size']))
            caption=row.get('caption') or row.get('caption_medium')
            if not isinstance(caption,str) or not caption.strip():continue
            if not isinstance(row.get('sha256'),str):continue
            w,h=int(row['w']),int(row['h'])
            buckets=[(256,256),(256,192),(192,256),(512,512),(512,384),(384,512)]
            candidates=[(tw,th) for tw,th in buckets if max(tw/w,th/h)<=1.05]
            if not candidates:continue
            tw,th=min(candidates,key=lambda s:(abs(math.log((w/h)/(s[0]/s[1]))),-s[0]*s[1]))
            rows.append({'id':str(row['id']),'off':int(entry['off']),'size':int(entry['size']),
                         'sha256':row['sha256'],'caption':caption,'w':w,'h':h,'target':[tw,th]})
        rows.sort(key=lambda r:r['off']);total+=len(rows)
        shards.append({'bucket':bucket,'key':key,'rows':rows})
        print('INDEX',len(shards),'eligible_images',len(rows),flush=True)
    result={'host':socket.gethostname(),'shards':shards,'route':c.evidence(),'total_images':total,
            'scope':'user supplied Taisu shards only; metadata cached; images remain on BOS'}
    Path(a.manifest).write_text(json.dumps(result,ensure_ascii=False))
    print('PREPARED',total,'images',len(shards),'shards',flush=True)

_client=None
def init_worker(credentials, bos_config=None):
    global _client
    _client=client(credentials, BosConfig.from_json(bos_config) if bos_config else None)
    Image.MAX_IMAGE_PIXELS=150_000_000

def request(task):
    bucket,key,rows=task;start=rows[0]['off'];end=rows[-1]['off']+rows[-1]['size']
    t=time.perf_counter();download_s=0.;count=0;useful=0
    try:
        blob=fetch(_client,bucket,key,start,end-start);download_s=time.perf_counter()-t
        decode_start=time.perf_counter();shapes={};checksum=0.
        for row in rows:
            payload=blob[row['off']-start:row['off']-start+row['size']]
            if hashlib.sha256(payload).hexdigest()!=row['sha256']:raise ValueError('SHA256Mismatch')
            with Image.open(io.BytesIO(payload)) as image:
                image=image.convert('RGB');w,h=image.size;tw,th=row['target']
                if max(tw/w,th/h)>1.05:raise ValueError('UpscaleLimitMismatch')
                scale=max(tw/w,th/h);sw,sh=round(w*scale),round(h*scale)
                image=image.resize((sw,sh),Image.Resampling.BICUBIC)
                left,top=(sw-tw)//2,(sh-th)//2
                arr=np.asarray(image.crop((left,top,left+tw,top+th)),dtype=np.float32)/127.5-1
                assert arr.shape==(th,tw,3) and np.isfinite(arr).all()
                checksum+=float(arr.mean());shapes[f'{tw}x{th}']=shapes.get(f'{tw}x{th}',0)+1
            count+=1;useful+=row['size']
        return {'ok':True,'images':count,'bytes':len(blob),'useful_bytes':useful,'request_s':download_s,
                'decode_s':time.perf_counter()-decode_start,'total_s':time.perf_counter()-t,'shapes':shapes,
                'checksum':checksum,'peers':_client.evidence()}
    except Exception as exc:
        return {'ok':False,'error':error_record(exc),'images':count,'bytes':0,
                'request_s':download_s,'total_s':time.perf_counter()-t,'peers':_client.evidence()}

def tasks_from(manifest,mode):
    tasks=[]
    for shard in manifest['shards']:
        rows=shard['rows'];chunk=1 if mode=='image' else 128
        for start in range(0,len(rows),chunk):
            # Bound both sample count and Range bytes: no huge hidden sparse reads.
            block=[]
            for row in rows[start:start+chunk]:
                if block and row['off']+row['size']-block[0]['off']>16*2**20:
                    tasks.append((shard['bucket'],shard['key'],block));block=[]
                block.append(row)
            if block:tasks.append((shard['bucket'],shard['key'],block))
    random.Random(42).shuffle(tasks)
    return tasks

def bench(a):
    manifest=json.loads(Path(a.manifest).read_text());tasks=tasks_from(manifest,a.mode)
    if not tasks or a.concurrency <= 0 or a.seconds <= 0 or a.max_gib <= 0 or a.target <= 0:raise ValueError('Empty manifest or invalid benchmark limits')
    limit=int(a.max_gib*2**30);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    rows=[];submitted_bytes=0;next_task=0;stop_reason='time';first_done=None
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.concurrency,mp_context=multiprocessing.get_context('spawn'),
            initializer=init_worker,initargs=(a.credentials,a.bos_config)) as pool:
        # Process startup is excluded. Tiny BOS requests establish each worker's route.
        warm=tasks[:a.concurrency]
        checks=list(pool.map(request,warm))
        if any(not x['ok'] for x in checks):raise RuntimeError('Warmup failed: '+json.dumps([x['error'] for x in checks if not x['ok']]))
        start=time.perf_counter();deadline=start+a.seconds;pending={}
        def submit():
            nonlocal next_task,submitted_bytes
            task=tasks[next_task%len(tasks)];size=task[2][-1]['off']+task[2][-1]['size']-task[2][0]['off']
            if submitted_bytes+size>limit:return False
            submitted_bytes+=size;next_task+=1;pending[pool.submit(request,task)]=None;return True
        for _ in range(a.concurrency):
            if not submit():break
        while pending:
            done,_=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                pending.pop(future);row=future.result();row['completed_s']=time.perf_counter()-start;rows.append(row)
                if first_done is None:first_done=row['completed_s']
                errors=sum(not x['ok'] for x in rows)
                if errors>=max(3,len(rows)*.05):stop_reason='errors';deadline=0
                if time.perf_counter()<deadline:
                    if not submit():stop_reason='byte_limit'
        elapsed=time.perf_counter()-start
    good=[x for x in rows if x['ok']];images=sum(x['images'] for x in good);received=sum(x['bytes'] for x in good)
    lat=[x['request_s'] for x in good];total=[x['total_s'] for x in good]
    pct=lambda vals:{str(p):float(np.percentile(vals,p)) for p in (50,90,95,99,100)} if vals else {}
    peers={json.dumps(p,sort_keys=True) for r in rows for p in r['peers']}
    shapes={}
    for row in good:
        for k,v in row['shapes'].items():shapes[k]=shapes.get(k,0)+v
    result={'host':socket.gethostname(),'transport':'pooled','bos_config':vars(BosConfig.from_json(a.bos_config) if a.bos_config else BosConfig()),'mode':a.mode,'concurrency':a.concurrency,'requested_seconds':a.seconds,
            'wall_seconds_including_drain':elapsed,'stop_reason':stop_reason,'requests':len(rows),'errors':len(rows)-len(good),
            'images':images,'bytes':received,'images_per_second':images/elapsed,'MiB_per_second':received/elapsed/2**20,
            'Gbps':received*8/elapsed/1e9,'average_image_bytes':sum(r['useful_bytes'] for r in good)/max(images,1),
            'read_amplification':received/max(sum(r['useful_bytes'] for r in good),1),
            'request_latency_seconds':pct(lat),'fetch_decode_latency_seconds':pct(total),'first_completed_s':first_done,
            'shape_counts':shapes,'route':[json.loads(p) for p in sorted(peers)],'target_images_per_second':a.target,
            'supply_headroom':images/elapsed/a.target,'unique_source_shards':len(manifest['shards']),
            'scope':manifest['scope'],'warmup_requests':len(checks),'warmup_bytes':sum(r['bytes'] for r in checks),'rows':rows}
    out.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','bench'])
    p.add_argument('--credentials',required=True);p.add_argument('--bos-config',help='Non-secret BosConfig JSON; defaults to public HTTPS');p.add_argument('--shards');p.add_argument('--manifest',required=True)
    p.add_argument('--mode',choices=['image','block128'],default='image');p.add_argument('--concurrency',type=int,default=8)
    p.add_argument('--seconds',type=float,default=30);p.add_argument('--max-gib',type=float,default=2)
    p.add_argument('--target',type=float,default=128*8*2/3);p.add_argument('--output',default='result.json');a=p.parse_args()
    try:prepare(a) if a.action=='prepare' else bench(a)
    except Exception as exc:
        print(json.dumps({'fatal':error_record(exc)}),flush=True);raise SystemExit(1)

if __name__ == '__main__':
    main()
