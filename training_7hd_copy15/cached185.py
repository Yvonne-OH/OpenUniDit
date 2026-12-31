"""Stream the precomputed epoch through rank-local 4-image slices. No wrapping or donors."""
import hashlib, json, random
from fractions import Fraction
from pathlib import Path
import numpy as np
from data.samplers.bucket_sampler import BucketBatchSampler

class CachedSampler(BucketBatchSampler):
    def __init__(self, bucket_indices, *, plan, **kwargs):
        self.path=Path(plan['path'])
        raw=(self.path/'plan.json').read_bytes()
        info=json.loads(raw)
        self.plan_id=hashlib.sha256(raw).hexdigest()
        self.block=info['block']
        super().__init__(bucket_indices, packed_indices=True, **kwargs)
        runtime=Path(next(iter(bucket_indices.values())).filename).parent
        if not (runtime==self.path.parent and runtime.parent.name==info['index']
                and list(self.bucket_indices)==info['buckets']==list(self.weights)
                and [len(x) for x in self.bucket_indices.values()]==info['counts']
                and info['request']==self.batch_size==4 and info['seed']==self.seed
                and self.drop_last and set(self.bucket_batch_sizes.values())=={4}
                and self.randomize_order_on_start and self.max_repeat_per_epoch is None
                and self.world_size>=16 and self.world_size%8==0 and 0<=self.rank<self.world_size
                and all(v>0 for v in self.weights.values()) and abs(sum(self.weights.values())-1)<1e-9):
            raise ValueError('185 sampler inventory or policy mismatch')
        self.pools={k:np.load(self.path/(k+'.npy'),mmap_mode='r',allow_pickle=False) for k in self.weights}
        for k,p in self.pools.items():
            if p.dtype!=np.int32 or p.shape!=(len(bucket_indices[k]),):
                raise ValueError('185 pool shape mismatch '+k)
        # A rank is a reader of the common permutation. A different initial IB
        # membership just changes global slice width, never the pool contents.
        limits=[n//(4*self.world_size) for n in info['counts']]
        weights=list(self.weights.values())
        total_weight=sum(weights)
        fractions=[Fraction(str(w)) for w in weights]
        target=min(int(cap*sum(fractions)/w) for cap,w in zip(limits,fractions))
        rng=random.Random()
        v,s,g=info['rng']
        rng.setstate((v,tuple(s),g))
        while target>0:
            quotas=self._integerize(target,[target*x/total_weight for x in weights])
            if all(x<=y for x,y in zip(quotas,limits)):break
            target-=1
        if target<1 or (self.world_size==info['world'] and target!=plan['updates']):
            raise ValueError('185 no-repeat quota changed')
        self.order=self._weighted_bucket_order(rng,target)
        self.quotas=dict(zip(self.weights,quotas))
        if len(self.order)!=target or any(self.order.count(k)!=n for k,n in self.quotas.items()):
            raise ValueError('185 inconsistent weighted plan')
    def _total_steps(self):
        return len(self.order)
    def __iter__(self):
        if self.epoch!=0 or self.tar_locality_order!=dict(version=1,block_samples=self.block,activation_epoch=0,activation_batch=0):
            raise ValueError('Only the precomputed first epoch with TAR locality is supported')
        if self.start_batch>len(self.order):
            raise ValueError('185 cursor out of range')
        width=self.world_size*4
        used=dict.fromkeys(self.weights,0)
        for step,key in enumerate(self.order):
            pos=used[key]+self.rank*4
            used[key]+=width
            if step>=self.start_batch:
                yield self.pools[key][pos:pos+4].tolist()
