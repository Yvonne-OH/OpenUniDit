"""Test the ZeRO-2 reduction stream priority only. No NCCL configuration change."""
from budget10_185 import controls
from schedule10_185 import gate
from switch10 import choose,safe
from diagnostic.qkv6.admit6 import admit_layout
LONG=('ZA1','ZB1','ZB2','ZA2')
def high(tag):return tag in ('Zprobe','ZB1','ZB2')
def select(scores):
    out=controls(3)
    seen=set()
    for r in scores:
        k=[[1280,720],[1024,1024]].index(r['size'])
        assert k not in seen and r['trial']=='FFN_down' and r['overlap'] is True and r['planar'] is bool(k)
        assert r['shape_ab']==[False,False] and r['layers'][0]==0 and 2<=r['layers'][1]<=(4,3)[k]
        assert len(r['deltas'])==3 and r['won'] is all(v>0 for v in r['deltas'][:2])
        assert min(r['min_free'],r['control_free'])>=5
        if r['won'] and r['min_free']>=5.25:out[str(k)][5]=r['layers'][1]
        seen.add(k)
    return out
def schedule(records,refs,routes,*,local=False,layout=(False,)*4):
    orig=controls(3)
    for k in (0,1):
        n=refs[str(k)][5]
        assert type(n)==int and (n==0 or 2<=n<=(4,3)[k])
        orig[str(k)][5]=n
    assert orig==refs
    for k in (0,1):
        cfg=tuple(controls(3)[str(k)][:8])
        planar=bool(k)
        yield ('base',k,1,0,0,'none',0,0,False,False,False,False)
        if not safe(records[-1]):continue
        if planar:
            if not layout[k]:continue
            yield ('layout_ref',k,*cfg,False,False)
            if not safe(records[-1]) or not admit_layout(k,2,False,[records[-1]]):continue
        yield ('ref',k,*cfg,False,planar)
        off=records[-1]
        if not gate(off):continue
        yield ('overlap',k,*cfg,True,planar)
        on=records[-1]
        if not safe(on) or on['free']<5.25:continue
        n=refs[str(k)][5]
        if n and choose(k,off,on,cfg[4],0)>=n:
            alt=tuple(refs[str(k)][:8])
            yield ('Dref',k,*alt,False,planar)
            trial=records[-1]
            if not safe(trial):continue
            if gate(trial) and trial['free']>=max(6.75,5.25+max(0,off['free']-on['free'])):
                yield ('Dprobe',k,*alt,True,planar)
                if not safe(records[-1]):continue
                if records[-1]['free']>=5.25:cfg=alt
        yield ('Zprobe',k,*cfg,True,planar)
        if not safe(records[-1]) or records[-1]['free']<5.25:continue
        for tag in LONG:
            yield (tag,k,*cfg,True,planar)
            if not safe(records[-1]):break
class Priority:
    def __init__(self,engine,cuda,device,clean):
        self.engine,self.cuda,self.clean=engine,cuda,clean
        self.original=clean(engine).reduction_stream
        self.train=cuda.current_stream()
        lo,hi=cuda.Stream.priority_range()
        if not (self.original.priority==lo==0 and hi<lo and self.original!=self.train):
            raise RuntimeError('unsupported stream priorities')
        self.fast=cuda.Stream(device=device,priority=hi)
        if self.fast.priority!=hi or self.fast in (self.train,self.original) or self.fast.device!=self.original.device:
            raise RuntimeError('invalid candidate stream')
        self.active=None
    def begin(self,tag,overlap):
        self.cuda.synchronize()
        z=self.clean(self.engine)
        if (self.active is not None or z.reduction_stream!=self.original or z.overlap_comm or
                self.cuda.current_stream()!=self.train or high(tag) and not overlap):
            raise RuntimeError('dirty start')
        self.active=self.fast if high(tag) else self.original
        z.reduction_stream=self.active
    def end(self):
        self.cuda.synchronize()
        z=self.clean(self.engine)
        if self.active is None or z.overlap_comm or z.reduction_stream!=self.active or self.cuda.current_stream()!=self.train:
            raise RuntimeError('dirty end')
        val=self.active.priority
        z.reduction_stream=self.original
        self.active=None
        return val
