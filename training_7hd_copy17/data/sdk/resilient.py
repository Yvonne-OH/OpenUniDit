"""BOS bounded retries + node-local shared block cache, used in killable decoders.

No sample substitution. Parent decoder enforces a wall deadline even for a
slow-drip socket; locks are released by the OS when a child is terminated.
"""
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import stat
import time

from .bos import BosConfig, BosReader, BosReadError
from .limits import MAX_BLOCK_BYTES, MAX_REQUEST_BYTES

_READERS = OrderedDict()


def validate_runtime(cfg):
    options = cfg.get('async_prefetch', {})
    if not isinstance(options, dict) or type(options.get('enabled', False)) is not bool:
        raise ValueError('BOS async_prefetch.enabled must be bool')
    if options.get('enabled', False):
        if options.get('mode','pfs_backed') not in ('pfs_backed','fixed_quota'):
            raise ValueError('Invalid BOS async_prefetch.mode')
        if options.get('read_range', 'block') not in ('block', 'image'):
            raise ValueError('Invalid BOS async_prefetch.read_range')
        coalesce = options.get('coalesce_ranges', False)
        if type(coalesce) is not bool or (
            coalesce and (options.get('read_range') != 'image' or
                          not options.get('node_shared_cache', True))
        ):
            raise ValueError('BOS coalesce_ranges requires image ranges and the node cache')
        concurrency=options.get('download_concurrency_per_node',2)
        if type(concurrency) is not int or concurrency<=0:
            raise ValueError('Invalid BOS optional download concurrency')
        for key, default in [('lookahead_batches',128), ('ready_queue_batches',4),
                             ('decoded_queue_batches',2), ('max_pfs_streak',8), ('max_download_rounds',3)]:
            if type(options.get(key,default)) is not int or options.get(key,default) <= 0:
                raise ValueError(f'Invalid BOS async_prefetch.{key}')
        if float(options.get('retry_cooldown_seconds',2)) < 0:
            raise ValueError('Invalid BOS retry_cooldown_seconds')
    BosConfig(**cfg.get('connection',{}))
    if not cfg.get('credentials_file'):
        raise ValueError('BOS credentials_file required when enabled')
    if not (options.get('enabled') and options.get('mode', 'pfs_backed') == 'pfs_backed'):
        try:
            credentials=json.loads(Path(cfg['credentials_file']).read_text())
            if not (credentials.get('ak') or credentials.get('accesskey')) or not (credentials.get('sk') or credentials.get('secretkey')):
                raise ValueError('missing keys')
        except Exception:
            raise ValueError('BOS credentials file missing or invalid') from None
    for key,default in [('max_attempts',4),('concurrency_per_node',8),('block_samples',128),
                        ('block_bytes',16*2**20),('cache_bytes',2*2**30)]:
        if type(cfg.get(key,default)) is not int or cfg.get(key,default) <= 0:
            raise ValueError(f'Invalid BOS {key}')
    if cfg.get('block_bytes',16*2**20) > 64*2**20:
        raise ValueError('BOS block_bytes exceeds range limit')
    if not 0 < cfg.get('retry_budget_seconds',40) < cfg.get('sample_deadline_seconds',45):
        raise ValueError('Retry budget must fit inside isolated sample deadline')
    if cfg.get('backoff_base_seconds',.5) < 0 or cfg.get('backoff_max_seconds',4) < 0:
        raise ValueError('Invalid backoff')


def _root(cfg):
    root=Path(os.path.expandvars(cfg.get('cache_dir',f'/tmp/giga-bos-{os.getuid()}')))
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    info=root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid!=os.getuid() or info.st_mode & 0o022:
        raise ValueError('BOS cache must be an owned, non-writable-by-others directory')
    return root


def _event(root, kind, **fields):
    # One bounded append log per node/cache root. No URLs or credentials.
    path=root/'events.jsonl'
    try:
        if path.exists() and path.stat().st_size >= 8*2**20:return
        fd=os.open(path,os.O_CREAT|os.O_APPEND|os.O_WRONLY,0o600)
        try:os.write(fd,(json.dumps(dict(time=time.time(),pid=os.getpid(),event=kind,**fields))+'\n').encode())
        finally:os.close(fd)
    except OSError:pass


@contextmanager
def _lease(root,name,count,deadline):
    fds=[];held=None
    try:
        for i in range(count):
            fds.append(os.open(root/f'{name}-{i}.lock',os.O_CREAT|os.O_RDWR,0o600))
        while held is None:
            if time.monotonic() >= deadline:raise TimeoutError('BOS lock/admission deadline')
            start=os.getpid()%count
            for i in range(count):
                fd=fds[(start+i)%count]
                try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);held=fd;break
                except BlockingIOError:pass
            if held is None:time.sleep(min(.05,max(0,deadline-time.monotonic())))
        yield
    finally:
        for fd in fds:
            if fd==held:fcntl.flock(fd,fcntl.LOCK_UN)
            os.close(fd)


def _reader_key(cfg):
    return json.dumps([os.getpid(),cfg['credentials_file'],cfg.get('connection',{})],sort_keys=True)


def discard_reader(cfg):
    reader = _READERS.pop(_reader_key(cfg), None)
    if reader is not None:
        reader.close()


def _reader(cfg):
    identity=_reader_key(cfg)
    if identity not in _READERS:
        _READERS[identity]=BosReader(cfg['credentials_file'],BosConfig(**cfg.get('connection',{})))
        while len(_READERS)>4:
            _,r=_READERS.popitem(last=False);r.close()
    _READERS.move_to_end(identity)
    return _READERS[identity]


def _transient(exc):
    status=getattr(exc,'status_code',None)
    if status is not None:return status in (408,425,429) or 500 <= status < 600
    return isinstance(exc,(TimeoutError,ConnectionError)) or (
        isinstance(exc,BosReadError) and exc.code in {
            'ConnectionError','ConnectTimeout','ReadTimeout','ReadTimeoutError','TimeoutError',
            'ProtocolError','ChunkedEncodingError','NewConnectionError','OSError','RangeLengthMismatch'})


def retry_read(read, cfg, deadline, on_retry=lambda **_:None):
    last=None
    for attempt in range(cfg.get('max_attempts',4)):
        if time.monotonic() >= deadline:break
        try:return read()
        except Exception as exc:
            last=exc
            if not _transient(exc):raise
            if attempt+1>=cfg.get('max_attempts',4):break
            delay=random.uniform(0,min(cfg.get('backoff_max_seconds',4),cfg.get('backoff_base_seconds',.5)*2**attempt))
            on_retry(attempt=attempt+1,error_type=type(exc).__name__,status=getattr(exc,'status_code',None))
            if time.monotonic()+delay>=deadline:break
            time.sleep(delay)
    raise BosReadError('RetryBudgetExhausted') from None


def _verify_image(payload, spec):
    if len(payload) != spec['size'] or hashlib.sha256(payload).hexdigest() != spec['sha256']:
        raise BosReadError('ImageHashMismatch')
    return payload


def _slice(blob, spec):
    start = spec['offset'] - spec['block_offset']
    if start < 0:
        raise BosReadError('ImageHashMismatch')
    return _verify_image(blob[start:start + spec['size']], spec)


def _read_cached_image(path, spec):
    start = spec['offset'] - spec['block_offset']
    size = spec['size']
    if start < 0 or size <= 0 or start + size > spec['block_size']:
        raise BosReadError('ImageHashMismatch')
    with path.open('rb') as block:
        block.seek(start)
        return _verify_image(block.read(size), spec)


def _publish(root,path,blob,cfg,deadline):
    limit=cfg.get('cache_bytes',2*2**30)
    if len(blob)>limit:return
    with _lease(root,'evict',1,deadline):
        files=[];total=0
        for p in root.glob('*.block'):
            try:info=p.stat();files.append((info.st_mtime,p,info.st_size));total+=info.st_size
            except FileNotFoundError:pass
        for _,old,size in sorted(files):
            if total+len(blob)<=limit:break
            try:old.unlink();total-=size
            except FileNotFoundError:pass
        tmp=root/f'{path.stem}.tmp.{os.getpid()}'
        # Clean abandoned partial blocks left by a terminated downloader.
        for old in root.glob('*.tmp.*'):
            try:
                pid=int(old.name.rsplit('.',1)[1])
                os.kill(pid,0)
            except ProcessLookupError:old.unlink(missing_ok=True)
            except (ValueError,PermissionError,FileNotFoundError):pass
        try:
            with open(tmp,'wb') as f:f.write(blob)
            os.replace(tmp,path)
        except OSError:
            # Cache is an optimization. Already verified memory bytes remain usable.
            _event(root,'cache_write_failed')
        finally:tmp.unlink(missing_ok=True)


def block_key(spec):
    identity=[spec['bucket'],spec['key'],spec['manifest_sha256'],spec['block_offset'],spec['block_size']]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def _read_block(reader, spec, cfg, deadline, on_retry=None):
    """Large individual images use multiple bounded GETs under one deadline."""
    size = spec['block_size']
    if not 0 < size <= MAX_BLOCK_BYTES:
        raise ValueError('Invalid BOS block size')
    limit = min(MAX_REQUEST_BYTES, cfg.get('connection', {}).get(
        'max_range_bytes', MAX_REQUEST_BYTES))
    if limit <= 0:
        raise ValueError('Invalid BOS request limit')
    chunks = []
    for offset in range(0, size, limit):
        count = min(limit, size - offset)
        chunk = retry_read(lambda: reader.read_range(spec['bucket'], spec['key'],
                            spec['block_offset'] + offset, count),
                           cfg, deadline, on_retry=on_retry)
        if len(chunk) != count:
            raise BosReadError('ShortBlockRange')
        chunks.append(chunk)
    return chunks[0] if len(chunks) == 1 else b''.join(chunks)


def adjacent_ranges(specs):
    """Group already pending image ranges from the same TAR and connection."""
    group = []
    for spec in sorted(specs, key=lambda spec: spec['block_offset']):
        start = spec['block_offset']
        end = start + spec['block_size']
        if group:
            connection = spec['runtime'].get('connection', {})
            max_bytes = min(8 * 2**20, connection.get('max_range_bytes', MAX_REQUEST_BYTES))
            opts = spec['runtime'].get('async_prefetch', {})
            gap = start - group_end
            # Extra gaps only for fixed quota. Bound extra bytes by payload.
            widened = (opts.get('segment_gap_kib') == 256 and
                       opts.get('mode') == 'fixed_quota' and gap <= 256*1024 and
                       (max(group_end,end)-group_start)*4 <= 5*(payload+end-start))
            if (gap > 64 * 2**10 and not widened) or max(group_end, end) - group_start > max_bytes or len(group) == 16:
                yield group
                group = []
        if not group:
            group_start, group_end = start, end
            payload = 0
        group.append(spec)
        payload += end-start
        group_end = max(group_end, end)
    if group:
        yield group


def cache_range_spec(spec, runtime):
    """Select the cache range at runtime without changing the dataset index."""
    options = runtime.get('async_prefetch', {})
    if not options.get('enabled', False) or options.get('read_range') != 'image':
        return spec
    start, size = spec['offset'], spec['size']
    if size <= 0 or start < spec['block_offset'] or start + size > spec['block_offset'] + spec['block_size']:
        raise ValueError('Image range is outside its BOS block')
    # Long and short captions for the same image continue to share one key.
    return dict(spec, block_offset=start, block_size=size)


def read_sample(spec,deadline=float('inf')):
    cfg=spec['runtime']
    spec = cache_range_spec(spec, cfg)
    if cfg.get('node_cache_dir') and not cfg.get('cache_only', False):
        from .node_cache import NodeCache
        return NodeCache(cfg).read_and_pin(spec, min(deadline,time.monotonic()+cfg.get('retry_budget_seconds',40)))
    root=_root(cfg)
    deadline=min(deadline,time.monotonic()+cfg.get('retry_budget_seconds',40))
    if spec['block_size']<=0 or spec['block_size']>MAX_BLOCK_BYTES:
        raise ValueError('Invalid BOS block')
    key=block_key(spec);path=root/(key+'.block')
    # Bounded striped locks avoid one lock inode per sample or shard.
    with _lease(root,f'block-{int(key[:8],16)%256}',1,deadline):
        try:
            payload=_read_cached_image(path,spec)
            try:os.utime(path,None)
            except FileNotFoundError:pass
            return payload
        except FileNotFoundError:pass
        except BosReadError:
            path.unlink(missing_ok=True);_event(root,'cache_hash_failed')
        if cfg.get('cache_only', False):
            raise BosReadError('ReadyCacheMissing')
        started=time.monotonic()
        admission_root = _root(dict(cfg, cache_dir=cfg.get('admission_dir', str(root))))
        with _lease(admission_root,'download',cfg.get('concurrency_per_node',8),deadline):
            reader=_reader(cfg)
            try:
                blob=_read_block(reader,spec,cfg,deadline,
                                 on_retry=lambda **kw:_event(root,'retry',**kw))
            except Exception as exc:
                _event(root,'read_failed',error_type=type(exc).__name__,code=getattr(exc,'code',None),status=getattr(exc,'status_code',None))
                raise
        try:
            payload=_slice(blob,spec)  # never cache a block with a known bad payload
        except BosReadError:
            _event(root,'source_hash_failed')
            raise
        try:
            _publish(root,path,blob,cfg,deadline)
        except (TimeoutError,OSError):
            # Cache contention/full disk must not discard verified network bytes.
            _event(root,'cache_publish_skipped')
        _event(root,'download',bytes=len(blob),seconds=time.monotonic()-started,route=reader.evidence())
        return payload
