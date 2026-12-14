"""Node-scoped BOS reservations, deduplicated downloads and pinned rank views."""
import json,os,time,uuid,fcntl
import re
from pathlib import Path
from .bos import BosReadError
from .resilient import _root,_lease,_reader,_read_block,_read_cached_image,_slice,_event,block_key

class NodeCache:
    def __init__(self,cfg):
        self.cfg=cfg
        self.root=_root(dict(cfg,cache_dir=cfg['node_cache_dir']))
        self.base=self.root.parent
        self.limit=int(cfg['node_cache_bytes'])
    def _claims(self):
        claims={}
        for owner in self.base.glob('async-rank*'):
            marker=owner/'owner.lock'
            try:
                fd=os.open(marker,os.O_RDWR)
            except FileNotFoundError:continue
            try:
                try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    path=owner/'node-reservations.json'
                    try:
                        claims[str(owner)] = json.loads(path.read_text())
                    except FileNotFoundError:
                        pass  # A rank may close while another inspects its lease.
                else:
                    # A terminal owner cannot hold live pins. Drop its hard
                    # links so the shared payload is eligible for reclamation.
                    for pin in owner.glob('*.block'):pin.unlink(missing_ok=True)
                    (owner/'node-reservations.json').unlink(missing_ok=True)
            finally:os.close(fd)
        return claims
    def _write(self,owner,values):
        path=Path(owner)/'node-reservations.json'
        temp=path.with_name('.reservations-'+uuid.uuid4().hex)
        temp.write_text(json.dumps(values));os.replace(temp,path)
    def reserve(self,owner,blocks):
        with _lease(self.root,'ledger',1,time.monotonic()+self.cfg.get('node_ledger_wait_seconds', 2)):
            claims=self._claims();existing=claims.get(str(owner),{})
            proposed=dict(existing,**blocks);claims[str(owner)]=proposed
            unique={}
            for entries in claims.values():
                for key,size in entries.items():
                    if key in unique and unique[key]!=size:raise ValueError('BOS block size conflict')
                    unique[key]=size
            if sum(unique.values())>self.limit:return False
            self._write(owner,proposed);return True
    def release(self,owner,keys):
        with _lease(self.root,'ledger',1,time.monotonic()+self.cfg.get('node_ledger_wait_seconds', 2)):
            path=Path(owner)/'node-reservations.json'
            values=json.loads(path.read_text()) if path.exists() else {}
            for key in keys:
                (Path(owner)/(key+'.block')).unlink(missing_ok=True)
                values.pop(key,None)
            self._write(owner,values)

    def reclaim_unused(self, *, idle_seconds):
        """Reclaim disposable payloads under the same lock as reserve and pin."""
        removed = 0
        reclaimed_bytes = 0
        with _lease(self.root, 'ledger', 1, time.monotonic() + .05):
            reserved = {key for entries in self._claims().values() for key in entries}
            cutoff = time.time() - idle_seconds if idle_seconds else float('inf')
            for block in self.root.glob('*.block'):
                if block.stem in reserved:
                    continue
                stat = block.stat()
                # A hard link being added or removed updates ctime. Use it as
                # the last-use time without an extra write on the decode path.
                if stat.st_nlink == 1 and stat.st_ctime <= cutoff:
                    block.unlink()
                    removed += 1
                    reclaimed_bytes += stat.st_size

            for staged in self.root.glob('*.tmp-*'):
                match = re.fullmatch(r'[0-9a-f]{64}\.tmp-([1-9][0-9]{0,9})', staged.name)
                if match is None:
                    continue
                try:
                    os.kill(int(match[1]), 0)
                except ProcessLookupError:
                    try:
                        stat = staged.stat()
                        if stat.st_ctime <= cutoff:
                            staged.unlink()
                            removed += 1
                            reclaimed_bytes += stat.st_size
                    except FileNotFoundError:
                        pass  # The worker may have exited after cleaning up.
                except (PermissionError, OverflowError):
                    continue
        if removed:
            _event(self.root, 'node_cache_reclaimed', files=removed, bytes=reclaimed_bytes)

    def _pin(self,path,owner):
        dest=Path(owner)/path.name
        try:os.link(path,dest)
        except FileExistsError:
            if not os.path.samefile(path,dest):raise BosReadError('CachePublishFailed')
    def read_and_pin(self,spec,deadline,*,fetch=None):
        key=block_key(spec);path=self.root/(key+'.block');owner=spec['runtime']['cache_dir']
        # This lock is node-shared, so duplicate rank requests perform one GET.
        with _lease(self.root,'block-'+key[:3],1,deadline):
            with _lease(self.root,'ledger',1,deadline):
                claims=self._claims()
                if key not in claims.get(str(owner),{}):raise BosReadError('CachePublishFailed')
                if path.exists():
                    self._pin(path,owner)
                    hit=True
                else:hit=False
            if hit:
                try:payload=_read_cached_image(path,spec)
                except BosReadError:
                    # Do not evict a block pinned by other readers.
                    raise BosReadError('ImageHashMismatch') from None
                _event(self.root,'shared_hit',bytes=len(payload));return payload
            blob = self.fetch(spec, deadline) if fetch is None else fetch(spec, deadline)
            payload=_slice(blob,spec)
            # Stage the payload outside the ledger. In-flight staging is
            # bounded by the number of download workers and their block sizes.
            tmp = self.root / f'{key}.tmp-{os.getpid()}'
            try:
                tmp.write_bytes(blob)
                with _lease(self.root,'ledger',1,deadline):
                    claims=self._claims()
                    reserved=set().union(*(set(v) for v in claims.values())) if claims else set()
                    if key not in claims.get(str(owner),{}):raise BosReadError('CachePublishFailed')
                    total=0;files=[]
                    for p in self.root.glob('*.block'):
                        st=p.stat();total+=st.st_size;files.append((st.st_mtime,p,st))
                    for _,p,st in sorted(files):
                        if total+len(blob)<=self.limit:break
                        if p.stem not in reserved and st.st_nlink==1:p.unlink();total-=st.st_size
                    if total+len(blob)>self.limit:raise BosReadError('CachePublishFailed')
                    os.replace(tmp,path)
                    self._pin(path,owner)
            finally:
                tmp.unlink(missing_ok=True)
            _event(self.root,'download',bytes=len(blob));return payload

    def fetch(self, spec, deadline):
        with _lease(self.base, 'download', self.cfg.get('concurrency_per_node', 2), deadline):
            return _read_block(_reader(self.cfg), spec, self.cfg, deadline,
                               on_retry=lambda **kw: _event(self.root, 'retry', **kw))
