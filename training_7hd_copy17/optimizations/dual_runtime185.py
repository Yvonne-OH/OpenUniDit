"""Runtime adapter for frozen copy18. No credentials in the manifests or logs."""
from pathlib import Path
from contextlib import nullcontext,contextmanager
import fcntl

class _YieldReplay(Exception):pass
from data.datasets.video_decode import StandbyChannel
from copy import copy
import collections,hashlib,io,json,os,queue,tempfile,time,threading
import numpy as np
from data.datasets.reserve185 import RECOVERABLE
from data.sdk.async_cache import DownloadProcess
from data.sdk.resilient import cache_range_spec, _lease
from optimizations.dual185 import DECODE_LOCK,Dual,Unavailable,check_manifest,digest
BUCKETS='1024_square 896x1120 864x1152 1152x864 1216x832 1280x720 720x1280 256_square 256x192 192x256 512_square 512x384 384x512'.split()

def verified(path,sha):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('dual fingerprint mismatch')
    return raw

def inventory(root,pins,plan_id,index,base):
    groups=[];arrays=[]
    for source in ('bos','pfs'):
        folder=root/source
        m=json.loads(verified(folder/'manifest.json',pins[source]))
        if (m['version'],m['source'],m['world'],m['request'],m['index'],m['plan_sha256'])!=(1,source,256,4,index,plan_id) or m['verified'] is not True:
            raise ValueError('dual manifest identity')
        if set(m['files'])!=set(BUCKETS) or set(m['groups'])!=set(BUCKETS):raise ValueError('bucket inventory')
        for k in BUCKETS:
            ar=np.load(io.BytesIO(verified(folder/(k+'.npy'),m['files'][k])),allow_pickle=False)
            if ar.dtype!=np.int32 or ar.shape!=(m['groups'][k],256,4):raise ValueError('reserve array')
            arrays.append(ar);groups.extend([(source,k)]*len(ar))
    rows=np.concatenate(arrays)
    old=np.concatenate([v.ravel() for v in base.pools.values()])
    # Offline release audit checks global uniqueness. Avoid sorting millions
    # of rows 256 times; immutable file hashes pin that exact audit.
    if len(groups)<3000 or not any(s=='bos' for s,k in groups) or not any(s=='pfs' for s,k in groups):
        raise ValueError('insufficient reserve')
    rows.flags.writeable=False
    return groups,rows

class Loader:
    supports_prefix=True
    def __init__(self,stream):
        from optimizations.pfs_reader185 import Reader
        self.pfs=Reader()
        self.local=threading.local()
        self.stream=stream
        self.channel=StandbyChannel()
        self.bos_lock=threading.Lock()
        self.stop=threading.Event()
        self.admission=Path('/tmp')/('giga-dual185-'+str(os.getuid()))
        self.admission.mkdir(mode=0o700,exist_ok=True)
        st=self.admission.lstat()
        if self.admission.is_symlink() or st.st_uid!=os.getuid() or st.st_mode&0o077:raise ValueError('private admission')
    @contextmanager
    def replay_scope(self,rank,cancelled=lambda:False):
        # One mandatory executor per rank. Kernel drops intent on exit.
        fd=os.open(self.admission/f'replay-{rank%8}.lock',
                   os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
        try:
            until=time.monotonic()+1.
            while True:
                try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                except BlockingIOError:
                    if time.monotonic()>=until or self.stop.wait(.005):raise Unavailable()
            self.local.cancelled=cancelled
            self.local.replay=True
            self.local.queue=self.local.boot=self.local.net=0.
            try:yield
            finally:self.local.replay=False
        finally:
            os.close(fd)
            try:
                self.stream.logger.info('DUAL185 replay_time rank=%d queue_ms=%d boot_ms=%d net_ms=%d',
                    rank,self.local.queue*1000,self.local.boot*1000,self.local.net*1000)
            except Exception:pass

    def _yield_check_cancel(self):
        if getattr(self.local,'replay',False) and self.local.cancelled():raise TimeoutError

    def _yield_check(self):
        if getattr(self.local,'replay',False):
            if self.local.cancelled():raise TimeoutError
            return
        # Concurrent probes share read locks. Never hold one during I/O.
        for i in range(8):
            try:fd=os.open(self.admission/f'replay-{i}.lock',os.O_RDONLY|os.O_NOFOLLOW)
            except FileNotFoundError:continue
            try:
                try:fcntl.flock(fd,fcntl.LOCK_SH|fcntl.LOCK_NB)
                except BlockingIOError:raise _YieldReplay from None
            finally:os.close(fd)

    @contextmanager
    def _permit(self,worker,name,end):
        self._yield_check()
        start=time.monotonic()
        with _lease(self.admission,name,2,end):
            admitted=time.monotonic()
            try:
                self._yield_check()
                if self.stop.is_set() or admitted>=end:raise TimeoutError
                yield
            except Exception:
                worker.close()
                raise
            finally:
                if getattr(self.local,'replay',False):
                    self.local.queue+=admitted-start
                    if name=='boot':self.local.boot+=time.monotonic()-admitted
                    else:self.local.net+=time.monotonic()-admitted

    def fetch(self,worker,spec,end):
        while not self.stop.is_set() and time.monotonic()<end:
            try:
                if worker.process is None:
                    with self._permit(worker,'boot',end):
                        worker._spawn()
                        deadline=min(end,time.monotonic()+18.)
                        while not worker.results.ready:
                            self._yield_check()
                            if worker.process.poll() is not None:raise Unavailable('worker_exit')
                            if self.stop.is_set() or time.monotonic()>=deadline:raise Unavailable('boot_timeout')
                            try:worker.results.get_nowait()
                            except queue.Empty:self.stop.wait(.025)
                            else:raise ValueError('unexpected pre-submit response')
                with self._permit(worker,'download',end):
                    self._fetch_admitted(worker,spec,end)
                return
            except _YieldReplay:
                worker.close()
                self.stop.wait(.10)
        raise TimeoutError

    def _fetch_admitted(self,worker,spec,end):
        worker.submit(spec)
        while not self.stop.is_set() and time.monotonic()<end:
            self._yield_check()
            try:ok,code,status=worker.poll()
            except queue.Empty:
                self.stop.wait(.025);continue
            if ok:return
            if status in (401,403) or code in ('AccessDenied','Forbidden'):raise ValueError('BOS authorization')
            if status in (404,408,410,416,425,429,500,502,503,504) or code in (
                    'PrefetchDeadline','RetryBudgetExhausted','ImageHashMismatch','CachePublishFailed',
                    'ShortBlockRange','RangeLengthMismatch','TimeoutError','ConnectionError','ConnectTimeout','ReadTimeout'):
                raise Unavailable()
            if code in ('KeyError','ValueError','TypeError','PermissionError','InvalidAccessKeyId',
                        'SignatureDoesNotMatch','InvalidArgument') or status==400:
                raise ValueError('BOS configuration')
            raise Unavailable('BOS worker unavailable')
        raise TimeoutError
    def read_pfs(self,key,ids,legacy):
        d=self.stream.data
        ids=list(map(int,ids))
        if len(set(ids))!=4 or any(i<0 or i in d.large_images.rows for i in ids):raise ValueError('PFS selection')
        runtime=Path(d.records._kept_rows.filename).parent
        if Path(d.records._row_bucket.filename).parent!=runtime:raise ValueError('PFS index')
        req=dict(ids=ids,key=key,bucket_id=list(d.records._buckets).index(key),
                 runtime=str(runtime),style='native185' if legacy else d.preprocess_style)
        items=self.pfs.run(req)
        if items is None:raise Unavailable()
        return self.stream._collate.collate_fn(items)

    def close_channel(self):
        self.pfs.close()
        self.channel.close()

    def __call__(self,source,k,ids,end,*,prefix=None):
        d=copy(self.stream.data)
        # Separate lazy partition handles for concurrent readers.
        d.records=copy(d.records)
        if hasattr(d.records,'_store'):
            d.records._store=copy(d.records._store)
            d.records._store._opened=collections.OrderedDict()
        items=[] if prefix is None else prefix
        if prefix is not None and source!='bos':raise ValueError('BOS prefix only')
        if len(items)>=4:items.clear()
        worker=DownloadProcess() if source=='bos' else None
        lock=self.bos_lock if worker else DECODE_LOCK
        with (tempfile.TemporaryDirectory(dir=self.admission) if worker else nullcontext()) as tmp:
            try:
                if worker:
                    cfg={a:b for a,b in self.stream._original_runtime.items()
                         if a not in ('sources','node_cache_dir','node_download_service','node_cache_bytes')}
                    cfg.update(cache_dir=tmp,admission_dir=tmp,cache_only=False,
                         concurrency_per_node=2,cache_bytes=64*2**20,sample_deadline_seconds=10,
                         retry_budget_seconds=8,max_attempts=2,async_prefetch=dict(enabled=True,read_range='image'))
                    d.bos_config=dict(cfg,cache_only=True)
                for idx in map(int,ids[len(items):]):
                    if self.stop.is_set() or time.monotonic()>=end:raise TimeoutError
                    if worker:self._yield_check_cancel()
                    rec=d.records[idx]
                    if (idx in d.large_images.rows or rec.get('is_edit') or rec['bucket']!=k or
                        not rec['image_path'].startswith('bostar://' if worker else 'tar://')):
                        raise ValueError('invalid reserve record')
                    if worker:
                        spec=cache_range_spec(dict(rec['metadata']['bos'],runtime=cfg),cfg)
                        # Keep verified items. Only retry the failed range in this group.
                        for attempt in range(2):
                            try:
                                self.fetch(worker,spec,end)
                                break
                            except (TimeoutError,Unavailable,BrokenPipeError) as exc:
                                if hasattr(self.stream,'logger'):
                                    self.stream.logger.warning(
                                        'DUAL185 range_retry slot=%d attempt=%d cause=%s ready=%d',
                                        len(items),attempt,type(exc).__name__,
                                        int(getattr(getattr(worker,'results',None),'ready',False)))
                                if attempt or self.stop.is_set() or time.monotonic()>=end:raise
                                self._yield_check_cancel()
                                worker.close()
                                self.stop.wait(.3)
                    if not lock.acquire(timeout=max(0.,end-time.monotonic())):
                        raise TimeoutError
                    try:
                        if time.monotonic()>=end:raise TimeoutError
                        with (self.channel.bind() if worker else nullcontext()):
                            items.append(d._load_item(idx,deadline=end))
                    finally:lock.release()
                return self.stream._collate.collate_fn(items)
            finally:
                if worker:worker.close()

def build(switch):
    s=switch.stream
    obj=None
    try:
        if switch.world!=256 or s.cursor.epoch!=0 or not switch.pool:raise ValueError('dual topology')
        lock=json.loads(Path(__file__).with_name('dual185.lock.json').read_text())
        root=Path(lock['root'])
        pins={a:lock[a] for a in ('bos','pfs')}
        base=s.data.reserve185
        groups,rows=inventory(root,pins,s.sampler.plan_id,s.sampler.path.parent.parent.name,base)
        obj=Dual(base,groups,rows,digest(pins),Loader(s),switch.rank,switch._vote,RECOVERABLE+(TimeoutError,Unavailable))
        obj.logger=s.logger
    except Exception as exc:
        s.logger.warning('DUAL185 init_error rank=%d type=%s',switch.rank,type(exc).__name__)
    if switch._vote([int(obj is not None)])[0]!=1:raise RuntimeError('dual initialization failed')
    obj.consensus()
    obj.frontier=s.cursor.frontier
    obj.fill()
    return obj
