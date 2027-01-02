"""Isolated admission layer. Fixed IDs. No remote client, cursor or sampler mutations."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading,os,json,hashlib,tempfile,time
import numpy as np

class Unavailable(Exception): pass

# video_decode._PERSISTENT_CLIENT has one pipe and one output directory.
# Lock only decode, never network, prefetch queueing, or collectives.
DECODE_LOCK=threading.Lock()

def _background():
    # Linux nice is per-thread. Keep the scheduler's existing affinity.
    if hasattr(os,'getpriority') and hasattr(os,'sched_getaffinity'):
        try:
            tid=threading.get_native_id()
            if os.getpriority(os.PRIO_PROCESS,tid)<5:
                os.setpriority(os.PRIO_PROCESS,tid,5)
        except (OSError,AttributeError):
            pass

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def check_manifest(rows, groups, buckets, forbidden, floor=3000):
    if len(buckets)!=13 or len(set(buckets))!=13: raise ValueError('bucket inventory')
    if rows.dtype!=np.int32 or rows.shape!=(len(groups),256,4) or np.any(rows<0):
        raise ValueError('reserve shape')
    if len(np.unique(rows))!=rows.size or np.isin(rows,forbidden).any():
        raise ValueError('row collision')
    for source in ('bos','pfs'):
        keys=[k for s,k in groups if s==source]
        if len(keys)<floor or not set(keys)<=set(buckets): raise ValueError('incomplete source')
    if any(s not in ('bos','pfs') for s,k in groups):raise ValueError('source')
    rows.flags.writeable=False

class Dual:
    def __init__(self,base,groups,rows,manifest_id,loader,rank,vote,transient):
        self.base=base
        self.ledger=base.ledger
        self.vote=vote
        self.rank=rank
        self.loader=loader
        self.transient=transient
        self.manifest_id=manifest_id
        self.groups=tuple(groups)
        self.bos_total=sum(s=='bos' for s,k in self.groups)
        self.rows=rows
        self.discarded=set()
        self.used=set()
        self.log={}
        if base.capacity!=925 or len(manifest_id)!=64:raise ValueError('wrong base')
        self.capacity=925+len(groups)
        for path in sorted(self.ledger.glob('*.json')):
            v=json.loads(path.read_bytes())
            i=v['group']
            if type(i)!=int or not 0<=i<self.capacity or i in self.used:raise ValueError('ledger collision')
            key=self.key(i)
            if v['actual']!=key or (i>=925 and (v.get('manifest')!=manifest_id )):
                raise ValueError('ledger identity')
            self.used.add(i)
            self.log[path.stem]=v
        self.latest={}
        for name,v in self.log.items():
            epoch,pos,num=name.split('-')
            if any(not a.isdecimal() or str(int(a))!=a for a in (epoch,pos,num)):
                raise ValueError('invalid ledger tag')
            head=epoch+'-'+pos
            attempt=int(num)
            old=self.log.get(head+'-'+str(attempt-1))
            if attempt and (not old or old['original']!=v['original']):
                raise ValueError('missing ledger predecessor')
            if 'replaces_bos' in v:
                if (not old or self.source(old['group'])!='bos' or self.source(v['group'])!='pfs'
                    or old['group']!=v['replaces_bos'] or old['actual']!=v['actual']):
                    raise ValueError('invalid BOS handoff')
            elif 'skips_group' in v:
                if (not old or old['group']!=v['skips_group'] or old['actual']!=v['actual']
                    or self.source(v['group'])=='legacy'):
                    raise ValueError('invalid standby handoff')
            elif attempt>1:raise ValueError('unlinked replacement')
            self.latest[head]=max(attempt,self.latest.get(head,-1))
        # Four resident slots, but at most one speculative loader per rank.
        # Never lower the priority of the caller or the mandatory replay pool.
        self.pool=ThreadPoolExecutor(1,thread_name_prefix='standby-local',
                                     initializer=_background)
        self.pending={}
        self.stop=threading.Event()
        self.retired=set()
        self.keys=list(dict.fromkeys(k for s,k in groups))
        self.logger=None
        self.frontier=0
        self.window=-1
        self.priority=ThreadPoolExecutor(1,thread_name_prefix="standby-replay")
        self.cooldown={}

    def key(self,i):
        return self.base.groups[i][0] if i<925 else self.groups[i-925][1]

    def source(self,i):
        return 'legacy' if i<925 else self.groups[i-925][0]

    def consensus(self):
        # Call after all ranks report successful validation, before training.
        h=digest([self.manifest_id,self.log])
        parts=[int(h[j:j+4],16) for j in range(0,64,4)]
        if self.vote(parts+[-v for v in parts])!=parts+[-v for v in parts]:
            raise RuntimeError('manifest or ledger divergence')

    def next_id(self,s,k):
        return next((i for i,pair in enumerate(self.groups,925)
            if pair==(s,k) and i not in self.used and i not in self.retired),-1)

    def _read(self,i,prefix=None):
        # Shared node admission + boot + downloads. PFS retains 30 s.
        budget=(60 if i in self.used else 90) if self.source(i)=='bos' else 30
        b=self.loader(self.source(i),self.key(i),self.rows[i-925,self.rank],time.monotonic()+budget,
                      **({} if prefix is None else dict(prefix=prefix)))
        n,c,t,h,w=b['pixel_values'].shape
        if (n,c,t)!=(4,3,1) or self.key(i)!=(f'{w}_square' if w==h else f'{w}x{h}'):
            raise ValueError('standby shape')
        return b

    def _replay(self,i):
        scope=getattr(self.loader,'replay_scope',None)
        if scope is None:return self._replay_bound(i)
        with scope(self.rank,lambda:i in self.discarded):
            return self._replay_bound(i)

    def _replay_bound(self,i):
        # One Future per committed ID. Retain only verified items for the
        # same immutable rank slice, including across an admission timeout.
        prefix=[] if getattr(self.loader,'supports_prefix',False) else None
        try:
            for attempt in range(2):
                if self.stop.is_set() or i in self.discarded:raise Unavailable()
                try:return self._read(i,prefix)
                except self.transient as exc:
                    if self.logger is not None:
                        self.logger.warning('DUAL185 replay_error rank=%d group=%d attempt=%d completed=%d kind=%s',
                            self.rank,i,attempt,len(prefix or ()),type(exc).__name__)
                    if attempt:raise
        finally:
            if prefix is not None:prefix.clear()

    def _preheat(self,i):
        # Retry in the same Future, on the lagging rank only. A peer which
        # already returned a verified batch keeps it until a global decision.
        # Spread the eight local ranks across a short interval without
        # consuming the transfer budget or delaying mandatory replay.
        if self.stop.wait((self.rank%8)*.35):raise Unavailable()
        # One future owns one immutable group and rank. Reuse only fully
        # decoded items in this invocation, never across a replay or new ID.
        prefix=[] if getattr(self.loader,'supports_prefix',False) else None
        try:
            return self._retry_group(i,prefix)
        finally:
            # Do not pin decoded arrays in a failed Future's traceback.
            if prefix is not None:prefix.clear()

    def _retry_group(self,i,prefix):
        for attempt in range(3):
            if self.stop.wait(((self.rank*17+i*7)%31)*.025+attempt*.35):
                raise Unavailable()
            try:return self._read(i,prefix)
            except Exception as exc:
                fatal=isinstance(exc,(ValueError,TypeError,KeyError,IndexError,AssertionError,
                                       PermissionError,ImportError,AttributeError))
                if self.logger is not None:
                    self.logger.warning('DUAL185 preheat_error rank=%d group=%d attempt=%d category=%s cause=%s underlying=%s',
                        self.rank,i,attempt,'config' if fatal else 'io_or_worker',
                        type(exc).__name__,type(exc.__context__).__name__)
                if fatal:raise
                if attempt==2:raise Unavailable() from None

    def warm(self,k,replay=None):
        # Nonblocking. Caller limits one slot per bucket, scheduled in the same
        # order on every rank. A recovered BOS allocation must be restaged.
        i=self.next_id('bos',k) if replay is None else replay
        if i<0:return
        if self.key(i)!=k or self.source(i)!='bos':raise ValueError('prefetch identity')
        if i in self.pending:return
        if replay is not None and len(self.pending)>=4:
            victim=next((j for j in reversed(self.pending) if j not in self.used),None)
            if victim is None:return
            self.pending.pop(victim).cancel()
        if len(self.pending)<4 and (replay is not None or self.cooldown.get(k,0)<=self.frontier):
            pool=self.priority if replay is not None else self.pool
            self.pending[i]=pool.submit(self._replay if replay is not None else self._preheat,i)

    def _probe(self,i):
        f=self.pending.get(i)
        if f is None or not f.done():return 0
        try:f.result()
        except self.transient:return -1
        except Exception:return -2
        return 1

    def _commit(self,name,record):
        # Single rank zero writer. Link is exclusive; a stale writer fails closed.
        fd,tmp=tempfile.mkstemp(dir=self.ledger,prefix='.dual-')
        try:
            with os.fdopen(fd,'w') as out:
                json.dump(record,out,sort_keys=True)
                out.flush();os.fsync(out.fileno())
            os.link(tmp,self.ledger/(name+'.json'))
            fd=os.open(self.ledger,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(fd)
            finally:os.close(fd)
        finally:os.unlink(tmp)

    def _advance(self,tag,k,attempt,i):
        # A fresh, already complete same-shape BOS group wins before disk.
        key=self.key(i)
        hot=self.next_id('bos',key)
        state,lo,neg=self.vote([self._probe(hot),hot,-hot])
        if lo!=-neg or state==-2:raise RuntimeError('standby divergence or configuration')
        g=hot if state==1 else self.next_id('pfs',key)
        if self.vote([g,-g,i,-i])!=[g,-g,i,-i]:
            raise RuntimeError('standby successor divergence')
        if g<0:
            if self.logger and not self.rank:
                self.logger.error('DUAL185 exhausted tag=%s bucket=%s attempts=%d',tag,key,attempt+1)
            raise RuntimeError('no unused same-bucket standby')
        head=f'{tag[0]}-{tag[1]}'
        name=f'{head}-{attempt+1}'
        rec=dict(group=g,original=k,actual=key,manifest=self.manifest_id)
        rec['replaces_bos' if self.source(i)=='bos' and self.source(g)=='pfs' else 'skips_group']=i
        ok=1
        if self.rank==0:
            try:self._commit(name,rec)
            except Exception:ok=0
        if self.vote([ok])[0]!=1:raise RuntimeError('standby publish failed')
        self.used.add(g);self.log[name]=rec;self.latest[head]=attempt+1
        if self.source(i)=='bos':
            self.discarded.add(i)
            task=self.pending.pop(i,None)
            if task is not None:task.cancel()
        if self.logger and not self.rank:
            self.logger.warning('DUAL185 skip tag=%s prior=%d next=%d attempt=%d source=%s',
                tag,i,g,attempt+1,self.source(g))
        return g

    def choose(self,tag,k,attempt=0):
        if attempt<0 or len(tag)!=2 or any(type(v)!=int or v<0 for v in tag):
            raise ValueError('tag')
        name=f'{tag[0]}-{tag[1]}-{attempt}'
        saved=self.log.get(name)
        if saved:
            i=saved['group']
            if saved['original']!=k:raise ValueError('replay bucket')
            if self.source(i)=='bos':
                self.warm(self.key(i),i)
                f=self.pending.get(i)
                if f:
                    try:f.result(timeout=.25)
                    except Exception:pass
                state=self.vote([self._probe(i)])[0]
                if state==-2:raise RuntimeError('mandatory replay configuration')
                if state!=1:return self._advance(tag,k,attempt,i)
                if self.logger and not self.rank:self.logger.info('DUAL185 replay group=%d',i)
            return i
        if attempt:raise RuntimeError('missing replacement')
        ordered=[k]+[a for a in self.keys if a!=k]
        candidates=[self.next_id('bos',a) for a in ordered]
        states=[self._probe(g) for g in candidates]
        n=len(states)
        results=self.vote(states+candidates+[-v for v in candidates])
        if any(a!=-b for a,b in zip(results[n:2*n],results[2*n:])) or -2 in results[:n]:
            raise RuntimeError('BOS configuration or ID divergence')
        ready=[]
        for g,state in zip(candidates,results):
            if state==1:ready.append(g)
            elif state==-1:
                if self.logger and not self.rank:self.logger.warning("DUAL185 retired group=%d reason=preheat_failed",g)
                self.retired.add(g)
                self.cooldown[self.key(g)]=self.frontier+50
                task=self.pending.pop(g,None)
                if task:task.cancel()
        if ready:i=ready[0]
        else:
            i=next((v for a in ordered if (v:=self.next_id('pfs',a))>=0),-1)
            if i<0:
                free=[j for j in range(925) if j not in self.used]
                i=next((j for j in free if self.key(j)==k),free[0] if free else -1)
        if i<0:raise RuntimeError('reserve exhausted')
        rec=dict(group=i,original=k,actual=self.key(i),manifest=self.manifest_id)
        if self.logger is not None and self.rank==0:
            self.logger.info('DUAL185 tag=%s requested=%s actual=%s group=%d source=%s all_ready=%d fallback=%d retired=%d',
                tag,k,self.key(i),i,self.source(i),len(ready),int(self.source(i)!='bos'),len(self.retired))
        ok=1
        if self.rank==0:
            try:self._commit(name,rec)
            except Exception:ok=0
        if self.vote([ok,i,-i])!=[1,i,-i]:raise RuntimeError('ledger publish failed')
        self.used.add(i);self.log[name]=rec;self.latest[name.rsplit('-',1)[0]]=0
        return i

    def replace(self,tag,k,stream=None):
        # The global quarantine vote has completed, but ranks must still
        # agree on the original tag and bucket before touching the ledger.
        sig=int(digest([tag,k])[:7],16)
        if self.vote([sig,-sig])!=[sig,-sig]:raise RuntimeError('dual request divergence')
        head=f'{tag[0]}-{tag[1]}'
        i=self.choose(tag,k,self.latest.get(head,0))
        while True:
            state=1
            batch=None
            try:
                source=self.source(i)
                if source=='bos':batch=self.pending.pop(i).result(timeout=0)
                elif hasattr(self.loader,'read_pfs'):
                    if source=='legacy':
                        key,row=self.base.groups[i]
                        ids=self.base.pools[key][row,self.rank]
                    else:ids=self.rows[i-925,self.rank]
                    batch=self.loader.read_pfs(self.key(i),ids,source=='legacy')
                    n,c,t,h,w=batch['pixel_values'].shape
                    if (n,c,t)!=(4,3,1) or self.key(i)!=(f'{w}_square' if w==h else f'{w}x{h}'):
                        raise ValueError('standby shape')
                elif source=='legacy':
                    with DECODE_LOCK:batch=self.base.load(stream,i)
                else:batch=self._read(i)
            except self.transient:state=-1
            except Exception:state=-2
            status=self.vote([state])[0]
            if status==-2:raise RuntimeError('fatal reserve configuration or resource')
            if status==1:
                if self.logger is not None and not self.rank:
                    self.logger.info('DUAL185 hit=%s group=%d tag=%s remaining_bos=%d remaining_pfs=%d',
                        self.source(i),i,tag,*self.remaining())
                return i,batch
            batch=None
            i=self._advance(tag,k,self.latest[head],i)

    def remaining(self):
        unavailable=self.used | self.retired
        bos=self.bos_total-sum(i>=925 and self.groups[i-925][0]=='bos' for i in unavailable)
        return bos,self.capacity-len(unavailable)-bos

    def fill(self):
        # Pre-stage mandatory replay groups before admitting new candidates.
        # Only the last durable attempt can run again.
        # Don't download/decode a superseded attempt or evict useful work for it.
        replay=sorted((int(n.split('-')[1]),v['group']) for n,v in self.log.items()
                      if v['group']>=925 and self.source(v['group'])=='bos'
                      and int(n.rsplit('-',1)[1])==self.latest[n.rsplit('-',1)[0]]
                      and int(n.split('-')[1])>=self.frontier)
        for pos,g in replay:
            if pos-self.frontier<=256:self.warm(self.key(g),g)
        # All ranks use the same ledger/frontier. Give imminent replay
        # exclusive new admission before speculative work can take either
        # per-node permit. Keep existing warm groups and the four-slot cap.
        if replay and replay[0][0]-self.frontier<=8:return
        for k in self.keys:
            if len(self.pending)>=4:break
            self.warm(k)

    def observe(self,frontier,force=False):
        self.frontier=frontier
        if not force and self.window==frontier//50:return
        self.window=frontier//50
        for i in list(self.pending):
            if i in self.used and not any(v['group']==i and int(n.split('-')[1])>=frontier for n,v in self.log.items()):
                self.pending.pop(i).cancel()
        # A fixed vector keeps the collective aligned even on an empty pool.
        ids=sorted(i for i in self.pending if i not in self.used)
        ids+= [-1]*(4-len(ids))
        result=self.vote([self._probe(i) for i in ids]+ids+[-i for i in ids])
        if result[4:8]!=[-i for i in result[8:]]:
            raise RuntimeError('standby prefetch ID mismatch')
        if -2 in result[:4]:
            raise RuntimeError('standby prefetch invalid configuration')
        for i,state in zip(ids,result):
            if state==-1:
                if self.logger and not self.rank:self.logger.warning("DUAL185 retired group=%d reason=preheat_failed",i)
                self.retired.add(i)
                self.cooldown[self.key(i)]=self.frontier+50
                self.pending.pop(i).cancel()
        self.fill()
        if self.logger is not None and self.rank==0:
            self.logger.info('DUAL185 snapshot frontier=%d world=256 all_ready=%d remaining_bos=%d remaining_pfs=%d retired=%d',
                             frontier,result[:4].count(1),*self.remaining(),len(self.retired))

    def close(self):
        self.stop.set()
        if hasattr(self.loader,"stop"):self.loader.stop.set()
        self.priority.shutdown(wait=True,cancel_futures=True)
        self.pool.shutdown(wait=True,cancel_futures=True)
        self.pending.clear()
        if hasattr(self.loader,'close_channel'):self.loader.close_channel()
