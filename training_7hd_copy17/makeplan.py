"""Offline, bounded-memory generation of the native shuffled TAR lanes."""
import numpy as np, ctypes as ct, random, time, hashlib, yaml, json, os
from pathlib import Path
from data.samplers.tar_locality import reorder_for_tar_locality

base=Path(__file__).resolve().parent
fn=ct.CDLL(str(base/'shuffle185.so')).perm185
fn.argtypes=[ct.c_void_p,ct.POINTER(ct.c_uint32),ct.c_void_p,ct.c_uint32]
fn.restype=ct.c_uint32
def shuffle(rng,a):
    assert a.ndim==1 and a.dtype==np.int32 and a.flags.c_contiguous and a.flags.writeable and len(a)<2**31
    ver,state,g=rng.getstate()
    rs=np.random.RandomState(0)
    rs.set_state(('MT19937',np.array(state[:-1],np.uint32),state[-1],0,0.))
    n=ct.c_uint32(len(a))
    while n.value>1:
        count=min(1<<22,n.value*2)
        start=rs.get_state()
        words=rs.randint(0,2**32,count,dtype=np.uint32)
        used=fn(a.ctypes.data,ct.byref(n),words.ctypes.data,count)
        if used<count:
            rs.set_state(start)
            rs.randint(0,2**32,used,dtype=np.uint32)
    _,keys,i,_,_=rs.get_state()
    rng.setstate((ver,tuple(map(int,keys))+(i,),g))

def test():
    r=random.Random(42); s=random.Random(42)
    for n in (0,1,2,3,4,71,256,123456,3000000):
        a=np.arange(n,dtype=np.int32); b=list(range(n))
        s.shuffle(b); shuffle(r,a)
        assert np.array_equal(a,b) and r.getstate()==s.getstate()
    print('CPython shuffle and RNG state equivalent',flush=True)

def main():
    test()
    c=yaml.safe_load((base/'../configs/stage_1_5b_qwen35_9b_tar_7hd_copy6.yaml').read_text())
    d=c['dataset']
    world=c['distributed']['world_size']
    index=next(Path(d['index_cache_dir']).glob('index_f367*'))
    while not list(index.glob('runtime_*/done.json')):
        if time.time()-started>900:raise TimeoutError
        time.sleep(3)
    [runtime]=[p.parent for p in index.glob('runtime_*/done.json')]
    print('Runtime',runtime,flush=True)
    out=runtime/f'order185_w{world}_s{c["seed"]}'
    assert not out.exists()
    tmp=out.with_suffix('.building')
    tmp.mkdir()
    off,vals,kept=[np.load(runtime/(k+'.npy'),allow_pickle=False) for k in ('bucket_off','bucket_vals','kept_rows')]
    counts=np.diff(off).tolist()
    assert len(counts)==len(d['buckets']) and min(counts)>world*4
    print('COUNTS',dict(zip(d['buckets'],counts)),flush=True)
    cols=[np.load(index/(k+'.npy'),allow_pickle=False) for k in ('src','stem','blob_off')]
    def read(i):
        rows=kept[i]
        return tuple(a[rows] for a in cols)
    rng=random.Random(c['seed'])
    block=d['tar_locality']['block_samples']
    def order_bucket(i,k):
        a=vals[off[i]:off[i+1]]
        t=time.time()
        seed_text=f"tar-locality-v1\0{c['seed']}\0{k}".encode()
        key=int.from_bytes(hashlib.sha256(seed_text).digest()[:8],"little")
        def progress(phase): print('BUCKET',k,len(a),round(time.time()-t,2),phase,flush=True)
        b=reorder_for_tar_locality(a,rank_batch_size=4,world_size=world,block_samples=block,seed=key,read_columns_fn=read,as_array=True,on_phase=progress)
        assert len(b)==len(a) and b.dtype==np.int32
        np.save(tmp/(k+'.npy'),b,allow_pickle=False)
        del b
        progress('done')
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as executor:
        jobs=[]
        for i,k in enumerate(d['buckets']):
            shuffle(rng,vals[off[i]:off[i+1]])
            jobs.append(executor.submit(order_bucket,i,k))
        for job in jobs:job.result()
    meta=dict(seed=c['seed'],world=world,request=4,block=block,buckets=d['buckets'],counts=counts,rng=rng.getstate(),index=index.name)
    (tmp/'plan.json').write_text(json.dumps(meta))
    os.rename(tmp,out)
    print('PLAN READY',out,round(time.time()-started,1),flush=True)
if __name__=='__main__':
    started=time.time()
    main()
