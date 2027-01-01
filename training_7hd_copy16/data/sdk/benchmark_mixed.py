"""CPU multi-pod supply test at 256 virtual GPU ranks; never GPU training.

Uses the production BOS block cache/retries and actual decode/resize. Each
virtual rank has a bounded 32-sample producer queue and consumes at B*G/step_s.
Placement must be read from the cluster API; pod count is not physical nodes.
"""
import argparse
import concurrent.futures
import hashlib
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import queue
import random
import socket
import threading
import time
import numpy as np
from PIL import Image
from . import resilient
from .bos import BosReadError


def atomic(path, obj):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(obj));os.replace(temp,path)


def worker(task):
    rank,world,records,cfg,out,case,args=task
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cfg=dict(cfg,cache_dir=f'/tmp/bos-supply-{hashlib.sha256(str(out).encode()).hexdigest()[:12]}-{os.environ.get("RANK","0")}')
    injected={'503':0,'timeout':0,'slow':0}
    original=resilient._reader
    if case=='faults':
        wrappers={}
        class FaultReader:
            def __init__(self,real):self.real=real;self.calls=0
            def evidence(self):return self.real.evidence()
            def read_range(self,*a):
                self.calls+=1
                if self.calls==1 and rank%8==0:
                    injected['503']+=1;raise BosReadError('RangeStatus',503)
                if self.calls==1 and rank%8==1:
                    injected['timeout']+=1;raise BosReadError('ReadTimeoutError')
                if self.calls==1 and rank%8==2:
                    injected['slow']+=1;time.sleep(1)
                return self.real.read_range(*a)
        def reader(config):
            r=original(config)
            if id(r) not in wrappers:wrappers[id(r)]=FaultReader(r)
            return wrappers[id(r)]
        resilient._reader=reader
    q=queue.Queue(maxsize=32);stop=threading.Event();errors=[];fetched=[];durations=[]
    def produce():
        try:
            for record in records[:args['samples']]:
                if stop.is_set():break
                spec=dict(record['metadata']['bos'],runtime=cfg);t=time.monotonic()
                blob=resilient.read_sample(spec,deadline=t+cfg['retry_budget_seconds'])
                with Image.open(io.BytesIO(blob)) as im:
                    im=im.convert('RGB');w,h=im.size
                    sizes=[(256,256),(256,192),(192,256),(512,512),(512,384),(384,512)]
                    sizes=[(tw,th) for tw,th in sizes if max(tw/w,th/h)<=1.05]
                    tw,th=min(sizes,key=lambda s:(abs(math.log((w/h)/(s[0]/s[1]))),-s[0]*s[1]))
                    from data.datasets.video_decode import resize_frames
                    arr=resize_frames([np.asarray(im)],tw,th,w,h,'cover').astype(np.float32)/127.5-1
                    checksum=float(arr.mean())
                durations.append(time.monotonic()-t);fetched.append(spec['sha256'])
                while not stop.is_set():
                    try:q.put(checksum,timeout=.1);break
                    except queue.Full:pass
        except Exception as e:
            errors.append({'type':type(e).__name__,'code':getattr(e,'code',None)})
        finally:
            while not stop.is_set():
                try:q.put(None,timeout=.1);break
                except queue.Full:pass
    atomic(out/f'ready-{rank}.json',{'host':socket.gethostname(),'rank':rank,'pid':os.getpid()})
    until=time.time()+900
    startfile=out/'start.json'
    while not startfile.exists():
        if rank==0 and len(list(out.glob('ready-*.json')))==world:
            atomic(startfile,{'start':time.time()+5,'world':world});break
        if time.time()>until:raise TimeoutError('Not all supply workers became ready')
        time.sleep(.5)
    start=json.loads(startfile.read_text())['start']
    time.sleep(max(0,start-time.time()))
    thread=threading.Thread(target=produce,daemon=True);thread.start()
    count=0;waits=[];late=[];t0=time.monotonic()
    period=args['step_seconds']/(args['batch']*args['accum'])
    # Full 32-sample prefill recorded separately; it is not hidden as throughput.
    warm=time.monotonic()
    while q.qsize()<min(32,args['samples']) and thread.is_alive() and not errors:
        if time.monotonic()-warm>60:break
        time.sleep(.01)
    warm_s=time.monotonic()-warm
    atomic(out/f'prefilled-{rank}.json',{'rank':rank,'warmup_seconds':warm_s,'errors':errors})
    consume_file=out/'consume.json';until=time.time()+180
    while not consume_file.exists():
        if rank==0 and len(list(out.glob('prefilled-*.json')))==world:
            atomic(consume_file,{'start':time.time()+2});break
        if time.time()>until:raise TimeoutError('Global prefill barrier timeout')
        time.sleep(.05)
    time.sleep(max(0,json.loads(consume_file.read_text())['start']-time.time()))
    consume_start=time.monotonic()
    completions=[]
    due=consume_start
    for i in range(min(args['samples'],len(records))):
        time.sleep(max(0,due-time.monotonic()))
        wait=time.monotonic()
        try:value=q.get(timeout=50)
        except queue.Empty:errors.append({'type':'ConsumerTimeout'});break
        waits.append(time.monotonic()-wait)
        if value is None:break
        late.append(max(0,time.monotonic()-due));count+=1
        completions.append(time.monotonic()-consume_start)
        due=time.monotonic()+period  # Compute cannot run faster to catch up after an I/O stall.
    elapsed=time.monotonic()-t0;stop.set();thread.join(timeout=1)
    report={'rank':rank,'host':socket.gethostname(),'case':case,'images':count,'produced':len(fetched),
            'unique_images':len(set(fetched)),'elapsed_seconds':elapsed,'warmup_seconds':warm_s,
            'consume_seconds':time.monotonic()-consume_start,'wait_seconds':sum(waits),
            'wait_p95':float(np.percentile(waits,95)) if waits else None,
            'late_max':max(late,default=0),'fetch_decode_p95':float(np.percentile(durations,95)) if durations else None,
            'errors':errors,'injected':injected,'completion_seconds':completions,'target_images_per_s':1/period}
    atomic(out/f'result-{rank}.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime',required=True);p.add_argument('--output',required=True)
    p.add_argument('--nodes',type=int,default=32);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--samples',type=int,default=256);p.add_argument('--step-seconds',type=float,default=3)
    p.add_argument('--batch',type=int,default=8);p.add_argument('--accum',type=int,default=2)
    a=p.parse_args();node=int(os.environ.get('RANK','0'));assert 0<=node<a.nodes
    from data.datasets.bos_dataset import load_sources,build_rows
    cfg=json.loads(Path(a.runtime).read_text());records=build_rows(load_sources(cfg))
    world=a.nodes*a.workers;out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    # Contiguous disjoint slices: each image belongs to exactly one virtual rank.
    # Adjacent slices can share an immutable block; no repeated image samples.
    partitions=[records[len(records)*i//world:len(records)*(i+1)//world] for i in range(world)]
    if min(map(len,partitions))<a.samples:raise ValueError('Not enough distinct images for this test')
    for case in ('clean','faults'):
        tasks=[(node*a.workers+i,world,partitions[node*a.workers+i],cfg,str(out/case),case,vars(a)) for i in range(a.workers)]
        with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            reports=list(pool.map(worker,tasks))
        cache=Path(f'/tmp/bos-supply-{hashlib.sha256(str(out/case).encode()).hexdigest()[:12]}-{node}')
        events=[json.loads(line) for line in (cache/'events.jsonl').read_text().splitlines()] if (cache/'events.jsonl').exists() else []
        network={'download_bytes':sum(e.get('bytes',0) for e in events),
                 'downloads':sum(e['event']=='download' for e in events),
                 'retries':sum(e['event']=='retry' for e in events),'cache_bytes':cfg.get('cache_bytes',2*2**30)}
        atomic(out/f'node-{node}-{case}.json',{'node':node,'host':socket.gethostname(),'results':reports,'network':network})
        # PyTorchJob may terminate workers when master exits: all pods must finish.
        until=time.time()+240
        while len(list(out.glob(f'node-*-{case}.json')))<a.nodes:
            if time.time()>until:raise TimeoutError('Node completion barrier timeout')
            time.sleep(.5)
    print(json.dumps({'node':node,'completed':True}),flush=True)

if __name__=='__main__':main()
