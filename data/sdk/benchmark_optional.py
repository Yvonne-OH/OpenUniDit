"""256 CPU consumer supply comparison, actual optional stream and PFS decode.

No GPUs or global step collectives. Two-rank Gloo protocol is tested separately.
Decoded images are reduced to checksums in this benchmark, not retained tensors.
"""
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import argparse
import hashlib
import io
import json
import logging
import multiprocessing as mp
import os
from pathlib import Path
import socket
import tempfile
import threading
import time

import numpy as np
from PIL import Image
import torch
from data.sdk.benchmark_mixed import atomic
from data.sdk.benchmark_async import barrier
from data.sdk.resilient import read_sample
from data.samplers.bucket_sampler import BucketBatchSampler
from optimizations.ready_data_stream import ReadyDataStream,REQUEST_KEY
from optimizations.opportunistic_bos import IndependentQuotaSampler,OptionalBosStream,DataQuotaExhausted


class ImageData:
    def __init__(self,pfs,bos,cfg):
        self.pfs,self.bos,self.bos_config=pfs,bos,cfg
        self.records=[{'image_path':('tar://' if i<len(pfs) else 'bostar://')+str(i)} for i in range(len(pfs)+len(bos))]
        self.bucket_indices={'256_square':list(range(len(self.records)))}
        self.mode_bucket_indices={'image:256_square':list(range(len(self.records)))}
    def __len__(self):return len(self.records)
    def bos_prefetch_specs(self,indices):return [self.bos[i-len(self.pfs)] for i in indices if i>=len(self.pfs)]
    def __getitem__(self,index):
        if index<len(self.pfs):
            row=self.pfs[index]
            with open(row['path'],'rb') as f:f.seek(row['offset']);blob=f.read(row['size'])
            assert len(blob)==row['size']
        else:blob=read_sample(dict(self.bos[index-len(self.pfs)],runtime=self.bos_config))
        with Image.open(io.BytesIO(blob)) as im:
            arr=np.asarray(im.convert('RGB').resize((256,256),Image.Resampling.BICUBIC),dtype=np.float32)/127.5-1
            checksum=float(arr.mean())
        return {'id':index,'checksum':checksum}


def collate(rows):return {'ids':[r['id'] for r in rows],'checksums':[r['checksum'] for r in rows]}


def worker(task):
    rank,world,pfs,bos,runtime,out,case=task
    torch.set_num_threads(1);os.environ['LOCAL_WORLD_SIZE']='8'
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cfg=dict(runtime,cache_dir='/tmp/optional-cache-'+hashlib.sha256(str(out).encode()).hexdigest()[:12],
             async_prefetch={'enabled':True,'mode':'pfs_backed','lookahead_batches':128,'download_concurrency_per_node':2})
    data=ImageData(pfs,bos,cfg);training={'num_workers':1,'prefetch_factor':2,'dataloader_timeout_seconds':90}
    stream=None;errors=[];ids=[];tags=[];waits=[];warm=0.;start=0.
    try:
        if case=='baseline':
            sampler=BucketBatchSampler({'256_square':list(range(len(pfs)))},8,seed=42,drop_last=True)
            stream=ReadyDataStream(data,sampler,training,logging.getLogger(case),collate_fn=collate)
        else:
            sampler=IndependentQuotaSampler(data,1,batch_size=8,seed=42,drop_last=True)
            stream=OptionalBosStream(data,sampler,training,logging.getLogger(case),signature='supply',collate_fn=collate)
        barrier(out,'start',rank,world)
        t0=time.monotonic();ready=stream.wait_ready(2,90);warm=time.monotonic()-t0
        if not ready['ready']:raise TimeoutError('PFS prefill failed')
        barrier(out,'consume',rank,world)
        start=time.monotonic();due=start
        limit=len(sampler) if case=='baseline' else len(sampler)+1
        for _ in range(limit):
            time.sleep(max(0,due-time.monotonic()))
            t=time.monotonic()
            try:batch=stream.next_batch()
            except DataQuotaExhausted:
                stream.quota_exhausted=True;break
            waits.append(time.monotonic()-t);ids+=batch['ids'];tags.append(batch[REQUEST_KEY])
            due=time.monotonic()+1.5
        time.sleep(max(0,due-time.monotonic()))
    except Exception as exc:errors.append(type(exc).__name__)
    finally:
        elapsed=time.monotonic()-start if start else 0
        summary=stream.summary() if case!='baseline' and stream is not None else {}
        if stream is not None:stream.close()
    report={'rank':rank,'case':case,'host':socket.gethostname(),'pfs_images':sum(i<len(pfs) for i in ids),
        'bos_images':sum(i>=len(pfs) for i in ids),'unique_requests':len(set(tuple(t) for t in tags)),
        'unique_samples':len(set(ids)),'requests':len(tags),'warmup_seconds':warm,'consume_seconds':elapsed,
        'wait_seconds':sum(waits),'wait_max':max(waits,default=0),'errors':errors,'quota':summary}
    atomic(out/f'result-{rank}.json',report);return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime',required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True)
    p.add_argument('--nodes',type=int,default=32);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--cases',default='baseline,blackhole')
    args=p.parse_args();node=int(os.environ.get('RANK','0'));world=args.nodes*args.workers
    cfg=json.loads(Path(args.runtime).read_text());inputs=json.loads(Path(args.manifest).read_text())
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    fault_counts={'requests':0}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            fault_counts['requests']+=1
            time.sleep(60)  # longer than each socket deadline; no bytes arrive
            try:self.send_response(503);self.end_headers()
            except (BrokenPipeError,ConnectionResetError):pass
    server=ThreadingHTTPServer(('0.0.0.0',0),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    failed=False
    with tempfile.TemporaryDirectory(prefix='optional-fault-') as private:
        fake=Path(private)/'fake.json';fake.write_text(json.dumps({'ak':'fake-only','sk':'fake-only'}));fake.chmod(0o600)
        for case in args.cases.split(','):
            runtime=dict(cfg)
            if case=='blackhole':
                runtime.update(credentials_file=str(fake),connection={'endpoint':f'http://{socket.gethostbyname(socket.gethostname())}:{server.server_port}',
                    'route':'private','path_style':True,'timeout':8})
            tasks=[]
            for i in range(args.workers):
                rank=node*args.workers+i
                tasks.append((rank,world,inputs['pfs'][rank*128:(rank+1)*128],inputs['bos'][rank*32:(rank+1)*32],runtime,str(out/case),case))
            with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn')) as pool:rows=list(pool.map(worker,tasks))
            failed|=any(r['errors'] or r['pfs_images']!=128 or r['bos_images']!=0 or r['unique_samples']!=128 for r in rows)
            atomic(out/f'node-{node}-{case}.json',{'node':node,'results':rows,'blackhole_requests':fault_counts['requests']})
            deadline=time.monotonic()+240
            while len(list(out.glob(f'node-*-{case}.json')))<args.nodes:
                if time.monotonic()>deadline:raise TimeoutError('Completion barrier')
                time.sleep(.2)
    server.shutdown();server.server_close()
    print(json.dumps({'node':node,'passed':not failed}),flush=True)
    if failed:raise SystemExit(2)

if __name__=='__main__':main()
