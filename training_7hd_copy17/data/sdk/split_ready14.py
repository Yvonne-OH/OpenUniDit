"""Two bounded per-source buffers. Keep original tag, item ordering and pixels."""
from threading import Lock

def source_cost(paths):
    if len(paths)!=4 or not all(isinstance(p,str) and p for p in paths):
        raise ValueError('expected four source paths')
    bos=sum(p.startswith('bostar://') for p in paths)
    return bos,4-bos

class Credits:
    """Dispatcher only plans issues. Consumer gives credits back on selection, never on decode."""
    def __init__(self, opts):
        if (opts.get('split_ready_batches')!={'bos':24,'pfs':24} or
            opts.get('bos_io_window')!=64 or opts.get('ready_tag_span')!=256 or
            opts.get('lookahead_batches')!=256 or opts.get('mode')!='fixed_quota' or
            not opts.get('ready_switch') or opts.get('pfs_backfill') or opts.get('defer_bad_blocks')):
            raise ValueError('unsupported split configuration')
        self.capacity=tuple(opts['split_ready_batches'][k]*4 for k in ('bos','pfs'))
        self.lock=Lock()
        self.planned={}
        self.issued={}
        self._empty=None
        self._revision=0

    def plan(self,tag,request,data):
        self._empty=None
        def path(idx):
            i=idx[0] if isinstance(idx,tuple) else idx
            return data.records[int(i)]['image_path']
        self.planned[tag]=source_cost([path(idx) for _,_,idx in request])

    def choose(self,pending,ready,end,recovery):
        with self.lock:
            revision=self._revision
            if self._empty==(revision,end):
                return None
            b,p=self.capacity
            for x,y in self.issued.values():
                b-=x
                p-=y
        # Always reserve for older requests even while their download stalls.
        # A full BOS lane must still permit a pure PFS request and vice versa.
        # Pending mutates only via plan/issue on the dispatcher thread.
        # A changed ready bit or a rescue can never bypass source credits.
        # Do not cache a miss if even one admissible tag might become ready.
        any_fit=False
        for index,(tag,_,specs) in enumerate(pending):
            if tag[1]>=end:break
            x,y=self.planned[tag]
            fits=x<=b and y<=p
            b=max(0,b-x)
            p=max(0,p-y)
            any_fit |= fits
            if fits and (not specs or (index==0 and recovery is not None) or ready(tag)):
                return index
            if b==p==0:break
        if not any_fit:
            self._empty=(revision,end)
        return None

    def issue(self,tag):
        with self.lock:
            if tag in self.issued:raise ValueError('duplicate tag')
            self.issued[tag]=self.planned[tag]
            self._revision+=1
            if any(sum(v[i] for v in self.issued.values())>n for i,n in enumerate(self.capacity)):
                raise ValueError('decode budget exceeded')

    def cancel(self,tag):
        with self.lock:
            del self.issued[tag]
            self._revision+=1

    def check(self,tag,cost):
        with self.lock:
            if self.issued[tag]!=cost:raise ValueError('source mismatch after decode')

    def consumed(self,tag):
        with self.lock:
            del self.issued[tag]
            self._revision+=1

class Decoded:
    """Each lane owns only its samples. Mixed batches share one payload without copying."""
    def __init__(self,credits):
        self.credits=credits
        self.bos={}
        self.pfs={}
        self.errors={}
        self.samples=[0,0]

    def __contains__(self,i):
        return i in self.bos or i in self.pfs or i in self.errors
    def __getitem__(self,i):
        if i in self.errors:return self.errors[i]
        return (self.bos if i in self.bos else self.pfs)[i][0]
    def __setitem__(self,i,entry):
        tag,batch,err=entry
        if i in self:raise ValueError('duplicate decoded tag')
        if err is not None:
            self.errors[i]=entry
            return
        paths=batch['image_paths']
        cost=source_cost(paths)
        self.credits.check(tag,cost)
        for j,lane in enumerate((self.bos,self.pfs)):
            if cost[j]:
                ids=tuple(k for k,x in enumerate(paths) if x.startswith('bostar://')==(j==0))
                lane[i]=(entry,ids)
                self.samples[j]+=len(ids)
                if self.samples[j]>self.credits.capacity[j]:raise ValueError('lane overflow')
    def pop(self,i):
        entry=self[i]
        self.errors.pop(i,None)
        for j,lane in enumerate((self.bos,self.pfs)):
            if i in lane:self.samples[j]-=len(lane.pop(i)[1])
        self.credits.consumed(entry[0])
        return entry
    def clear(self):
        self.bos.clear()
        self.pfs.clear()
        self.errors.clear()
        self.samples[:]=[0,0]
