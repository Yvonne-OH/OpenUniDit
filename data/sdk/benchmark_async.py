"""CPU supply benchmark: real PFS + public BOS, fixed finite per-rank quotas.

32 pods x 8 consumers model 256 GPU consumers, not 256 GPUs or 32 physical
hosts. Uses production async dispatcher/cache, decode/resize checksums, bounded
queues and paced consumption. No model, gradients or GPU collective timings.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import socket
import threading
import time

import numpy as np
from PIL import Image
from .async_cache import BlockPrefetcher,ReadyDispatcher,_download_worker,new_cache,remove_cache
from . import resilient
from .bos import BosReadError
from .benchmark_mixed import atomic


def inject_faults(runtime):
    original=resilient._reader
    wrappers={}
    class Reader:
        def __init__(self,real):self.real=real;self.calls=0
        def evidence(self):return self.real.evidence()
        def read_range(self,*args):
            self.calls+=1
            if self.calls==2:
                kind=runtime.get('_fault_kind',-1)
                if kind in (0,1,2):resilient._event(Path(runtime['cache_dir']),'fault_injected',fault_kind=kind)
                if kind==0:raise BosReadError('RangeStatus',503)
                if kind==1:raise BosReadError('ReadTimeoutError')
                if kind==2:time.sleep(8)
            return self.real.read_range(*args)
    def get(config):
        r=original(config)
        if id(r) not in wrappers:wrappers[id(r)]=Reader(r)
        return wrappers[id(r)]
    resilient._reader=get


def fault_download_worker(commands,results):
    # Read the first job to obtain test-only fault policy, then preserve protocol.
    first=commands.get()
    if first is None:return
    inject_faults(first['runtime'])
    class First:
        def __init__(self):self.first=first
        def get(self):
            if self.first is not None:
                value=self.first;self.first=None;return value
            return commands.get()
    _download_worker(First(),results)


def barrier(out,prefix,rank,world,timeout=300):
    atomic(out/f'{prefix}-{rank}.json',{'rank':rank,'host':socket.gethostname()})
    deadline=time.monotonic()+timeout;start=out/f'{prefix}-start.json'
    while not start.exists():
        if rank==0 and len(list(out.glob(prefix+'-[0-9]*.json')))==world:
            atomic(start,{'start':time.time()+2});break
        if time.monotonic()>deadline:raise TimeoutError(prefix)
        time.sleep(.1)
    time.sleep(max(0,json.loads(start.read_text())['start']-time.time()))


def worker(task):
    rank,world,bos,pfs,cfg,out,case,groups_count=task
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    base=Path('/tmp/bos-async-supply-'+hashlib.sha256(str(out).encode()).hexdigest()[:12]);base.mkdir(exist_ok=True,mode=0o700)
    cache,lock=new_cache(base,rank)
    runtime=dict(cfg,cache_dir=str(cache),admission_dir=str(base),cache_bytes=cfg.get('cache_bytes',2*2**30)//8,
                 _fault_kind=rank%8 if 'fault' in case else -1)
    # Fixed 25% BOS / 75% PFS finite batch quota; no replacements.
    rows=[];requests=[]
    for j in range(groups_count):
        groups=[('bos',bos[j*8:(j+1)*8])]+[('pfs',pfs[j*24+k*8:j*24+(k+1)*8]) for k in range(3)]
        for kind,group in groups:
            request=[]
            for spec in group:
                request.append((0,len(requests),len(rows)));rows.append((kind,spec))
            requests.append(request)
    assert len(rows)==groups_count*32 and all(len(r)==8 for r in requests)
    ready=queue.Queue(4);jobs=queue.Queue(4);stop=threading.Event();errors=[];decoded=[];counts={'bos':0,'pfs':0}
    options={'lookahead_batches':128,'ready_queue_batches':4,'max_pfs_streak':8,'max_download_rounds':3}
    async_mode=case.startswith('async')
    from data.sdk.benchmark_async import fault_download_worker as canonical_worker
    prefetch=BlockPrefetcher(runtime,options,worker_target=canonical_worker)
    dispatch=ReadyDispatcher(requests,lambda indices:[rows[i][1] for i in indices if rows[i][0]=='bos'],jobs,prefetch,options,1)
    if not async_mode:inject_faults(runtime)
    def produce():
        try:
            source=iter(requests) if not async_mode else iter(jobs.get,None)
            for request in source:
                if stop.is_set():break
                checks=[]
                for _,_,idx in request:
                    kind,spec=rows[idx]
                    if kind=='bos':blob=resilient.read_sample(dict(spec,runtime=dict(runtime,cache_only=async_mode)))
                    else:
                        with open(spec['path'],'rb') as f:f.seek(spec['offset']);blob=f.read(spec['size'])
                        if len(blob)!=spec['size']:raise ValueError('Short PFS read')
                    with Image.open(io.BytesIO(blob)) as im:
                        # CPU stress decode to a fixed 256-square output, not the
                        # training bucket distribution. Avoid giant tensor IPC.
                        arr=np.asarray(im.convert('RGB').resize((256,256),Image.Resampling.BICUBIC),dtype=np.float32)/127.5-1
                        checks.append(float(arr.mean()))
                    counts[kind]+=1
                tag=tuple(request[0][:2]);decoded.append(tag)
                if async_mode:dispatch.release(tag)
                while not stop.is_set():
                    try:ready.put((tag,checks),timeout=.1);break
                    except queue.Full:pass
        except Exception as exc:errors.append({'type':type(exc).__name__,'code':getattr(exc,'code',None)})
    barrier(out,'start',rank,world)
    t0=time.monotonic()
    if async_mode:dispatch.start()
    thread=threading.Thread(target=produce,daemon=True);thread.start()
    while ready.qsize()<2 and thread.is_alive() and not errors and not dispatch.error:
        if time.monotonic()-t0>90:break
        time.sleep(.01)
    warm=time.monotonic()-t0
    barrier(out,'consume',rank,world)
    start=time.monotonic();due=start;waits=[];tags=[];completions=[]
    try:
        for _ in requests:
            time.sleep(max(0,due-time.monotonic()))
            wait=time.monotonic()
            while True:
                if errors or dispatch.error:raise RuntimeError('Producer failed')
                try:tag,_=ready.get(timeout=.2);break
                except queue.Empty:
                    if time.monotonic()-wait>150:raise TimeoutError('Ready queue')
            tags.append(tag);waits.append(time.monotonic()-wait)
            completions.append(time.monotonic()-start)
            due=time.monotonic()+1.5
        time.sleep(max(0,due-time.monotonic()))
    except Exception as exc:errors.append({'type':type(exc).__name__})
    finally:
        consume_seconds=time.monotonic()-start
        stop.set()
        if async_mode:dispatch.close()
        else:prefetch.close()
        thread.join(timeout=2)
    events=[]
    if (cache/'events.jsonl').exists():events=[json.loads(s) for s in (cache/'events.jsonl').read_text().splitlines()]
    report=dict(rank=rank,host=socket.gethostname(),case=case,images=len(tags)*8,counts=counts,
        unique_requests=len(set(tags)),expected_requests=len(requests),warmup_seconds=warm,
        consume_seconds=consume_seconds,elapsed_seconds=time.monotonic()-t0,wait_seconds=sum(waits),
        wait_max=max(waits,default=0),errors=errors,dispatch_error=type(dispatch.error).__name__ if dispatch.error else None,
        dispatch_error_detail=str(dispatch.error) if dispatch.error else None,
        network_errors=[{k:e.get(k) for k in ['event','error_type','code','status']} for e in events if e['event'].endswith('failed')],
        network_bytes=sum(e.get('bytes',0) for e in events),network_downloads=sum(e['event']=='download' for e in events),
        network_retries=sum(e['event']=='retry' for e in events),
        injected_faults=[e['fault_kind'] for e in events if e['event']=='fault_injected'],cache_stats=dict(prefetch.stats),
        dispatch_stats=dict(dispatch.stats),completion_seconds=completions)
    atomic(out/f'result-{rank}.json',report)
    if not thread.is_alive():remove_cache(cache,lock)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime',required=True);parser.add_argument('--manifest',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--nodes',type=int,default=32);parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--groups',type=int,default=4)
    parser.add_argument('--cases',default='sync_faults,async_clean,async_faults')
    args=parser.parse_args();node=int(os.environ.get('RANK','0'));world=args.nodes*args.workers
    cfg=json.loads(Path(args.runtime).read_text());inputs=json.loads(Path(args.manifest).read_text())
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    assert len(inputs['bos'])>=world*args.groups*8 and len(inputs['pfs'])>=world*args.groups*24
    failed=False
    for case in args.cases.split(','):
        tasks=[]
        for i in range(args.workers):
            rank=node*args.workers+i
            part=inputs['bos'][len(inputs['bos'])*rank//world:len(inputs['bos'])*(rank+1)//world]
            selected=[row for j in range(4) for row in part[len(part)*j//4:len(part)*j//4+args.groups*2]]
            tasks.append((rank,world,selected,inputs['pfs'][rank*args.groups*24:(rank+1)*args.groups*24],cfg,str(out/case),case,args.groups))
        with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn')) as pool:reports=list(pool.map(worker,tasks))
        failed |= any(r['errors'] or r['dispatch_error'] or r['images']!=args.groups*32 or r['unique_requests']!=args.groups*4 for r in reports)
        atomic(out/f'node-{node}-{case}.json',{'node':node,'host':socket.gethostname(),'reports':reports})
        deadline=time.monotonic()+300
        while len(list(out.glob(f'node-*-{case}.json')))<args.nodes:
            if time.monotonic()>deadline:raise TimeoutError('Node completion barrier')
            time.sleep(.5)
    print(json.dumps({'node':node,'completed':True,'passed':not failed}),flush=True)
    if failed:raise SystemExit(2)

if __name__=='__main__':main()
