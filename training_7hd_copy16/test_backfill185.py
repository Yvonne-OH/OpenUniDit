from types import SimpleNamespace as NS
import collections
from data.sdk.pfs_backfill import BucketBackfill
import random
def check(seed, n=235, period=47):
    rand=random.Random(seed)
    order=[rand.randrange(6) for i in range(n)]
    sources=[int(rand.random()>.16) for _ in order]
    class Rows:
        _store=NS(uri_schemes=['tar','bostar'])
        def read_source_ids(self,ids):return [sources[i//4] for i in ids]
    def specs(ids):return [ids[0]//4] if sources[ids[0]//4] else []
    class Pins:
        def __init__(self):self.requests={}
        def ready(self,t):return t in self.requests and self.requests[t][0]%3!=1
        def release(self,t):self.requests.pop(t,None)
    opts=dict(mode='fixed_quota',fixed_quota_node_download=True,pfs_scan_batches=42,pfs_wait_ms=1,decode_window=4)
    cursor=NS(epoch=0,ranges=[],length=n,frontier=0)
    stream=NS(options=opts,cursor=cursor,sampler=NS(order=order),data=NS(records=Rows()),training_cfg=dict(checkpointing_steps=period,max_epochs=1),_background_poll=False)
    b=BucketBackfill(stream)
    p=Pins()
    d=NS(prefetcher=p,decode_window=4,stats=collections.Counter(),specs_fn=specs,requests=iter([[(0,i,i*4+j) for j in range(4)] for i in range(n)]))
    pending=[]
    seen=[]
    for i in range(n):
        while len(pending)<min(n-i,8):
            req=b.pull(d.requests)
            tag=req[0][:2]
            sp=specs([x[2] for x in req])
            if sp:assert p.requests.setdefault(tag,sp)==sp
            pending.append((tag,req,sp))
        b.reap(p,pending)
        if pending[0][2] and not p.ready(pending[0][0]):
            b.try_swap(d,pending)
            b.since=0
            b.try_swap(d,pending)
        tag,req,sp=pending.pop(0)
        j=req[0][2]//4
        assert order[i]==order[j] and i//period==j//period
        assert tag==(0,i) and req==[(0,i,4*j+k) for k in range(4)] and p.requests.get(tag,[])==sp==specs([4*j])
        p.release(tag)
        cursor.frontier+=1
        seen.append(j)
        if (i+1)%period==0:
            assert sorted(seen)==list(range(i+1))
    assert not b.held and not b.reserve and not p.requests and sorted(seen)==list(range(n))
    return d.stats['pfs_swaps'],d.stats['ready_bos_swaps']
out=[check(i) for i in range(256)]
print('PASS 256 rank simulations 60160 requests, exact interval quotas and bucket, PFS / ready BOS',*[sum(v) for v in zip(*out)])

def pressure():
    # A rank with space for one batch. Moving delayed 4 to slot 6 must
    # let 5 enter after 4's original network operation finishes.
    b=BucketBackfill.__new__(BucketBackfill)
    b.order=['x']*8
    b.period=b.scan=8
    b.cursor=NS(frontier=4)
    b.start=0
    b.wait=0
    b.waiting=b.checked=None
    b.held=set()
    q=[((0,i),[(0,i,i*4+j) for j in range(4)], [i] if i!=6 else []) for i in [4,5,6]]
    pins={(0,4):[4]}
    p=NS(requests=pins,ready=lambda t:False,release=pins.pop)
    d=NS(prefetcher=p,stats=collections.Counter(),decode_window=4)
    b.try_swap(d,q)
    b.try_swap(d,q)
    assert pins=={(0,6):[4]} and q[0][1][0][2]==24 and q[2][1][0][2]==16
    b.reap(p,q[1:])
    assert b.held=={(0,6)}
    p.ready=lambda t:True
    b.reap(p,q[1:])
    assert not pins and not b.held
    print('PASS constrained admission under delayed PFS swap')
pressure()

def cooldown():
    from data.sdk.async_cache import BlockPrefetcher,PrefetchFailure
    from unittest.mock import patch
    from pathlib import Path
    import yaml
    opts=yaml.safe_load(Path('../configs/stage_1_5b_qwen35_9b_tar_7hd_copy6.yaml').read_text())['dataset']['bos_dataset']['async_prefetch']
    p=NS(stats=collections.Counter(),options=opts,root=None)
    row={'attempts':5}
    with patch('data.sdk.resilient._event'):
        def run(outcome):BlockPrefetcher._finish_download(p,row,outcome,300.)
        run((False,'RetryBudgetExhausted',None))
        assert row['recoveries']==1 and row['attempts']==0 and 330<=row['not_before']<=338
        row['attempts']=5
        run((False,'RetryBudgetExhausted',None))
        assert row.pop('failure')=='timeout'
        run((False,'RangeStatus',404))
        assert row.pop('failure')=='missing'
        for x in [(False,'ImageHashMismatch',None),(False,'Forbidden',403),(False,'AccessDenied',None)]:
            try:run(x)
            except PrefetchFailure:pass
            else:raise AssertionError()
        assert p.stats['cooldown_rounds']==1 and not row.get('ready')
    print('PASS bounded cooldown, no masked hash / access failures')
cooldown()
