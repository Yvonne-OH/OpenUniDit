"""Restartable BOS partitions and a text-zero-copy composite training index."""
import collections
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time
import uuid
import numpy as np

NUMERIC = dict(sid=np.int64, w=np.int32, h=np.int32, src=np.uint16,
               stem=np.uint32, is_edit=np.bool_, kind=np.uint8,
               blob_off=np.int64, blob_size=np.int64, meta_kind=np.uint8)


def load_part(path):
    from data.datasets.image_database import _ColumnarIndex
    path = Path(path)
    return _ColumnarIndex.load(path, json.loads((path / 'meta.json').read_text()))


class CompositeIndex:
    """Contiguous numeric columns for existing samplers; lazy text mappings."""
    def __init__(self, directory, meta):
        self.n_image, self.n_edit = meta['n_image'], meta['n_edit']
        self.sources, self.stems = meta['sources'], meta['stems']
        self.source_dirs, self.uri_schemes = meta['source_dirs'], meta['uri_schemes']
        self.parts = meta['parts']
        self.ends = np.cumsum([p['stop'] - p['start'] for p in self.parts])
        if (int(self.ends[-1]) if len(self.ends) else 0) != len(self):
            raise ValueError('Composite partition count mismatch')
        for key, dtype in NUMERIC.items():
            arr = np.load(Path(directory) / (key + '.npy'), mmap_mode='r')
            if arr.dtype != dtype or arr.shape != (len(self),):
                raise ValueError('Invalid composite column: ' + key)
            setattr(self, key, arr)
        self._opened = collections.OrderedDict()
        self._pid = os.getpid()

    def __len__(self):
        return self.n_image + self.n_edit

    def row_dict(self, i, bucket=None):
        i = int(i)
        if not 0 <= i < len(self):
            raise IndexError(i)
        if self._pid != os.getpid():
            self._opened.clear()
            self._pid = os.getpid()
        j = int(np.searchsorted(self.ends, i, side='right'))
        part = self.parts[j]
        path = part['path']
        store = self._opened.pop(path, None)
        if store is None:
            store = load_part(path)
        self._opened[path] = store
        while len(self._opened) > 8:
            self._opened.popitem(last=False)
        offset = 0 if j == 0 else int(self.ends[j - 1])
        return store.row_dict(part['start'] + i - offset, bucket=bucket)


def compose(directory, fingerprint, parts, n_image, n_edit, stats):
    """Copy only numeric columns, preserving order and source/stem identities."""
    from data.datasets.image_database import _INDEX_FORMAT_VERSION
    directory = Path(directory)
    stage = directory.with_name(directory.name + '.compose-' + uuid.uuid4().hex)
    stage.mkdir(parents=True)
    n = n_image + n_edit
    columns = {k: np.lib.format.open_memmap(stage / (k + '.npy'), mode='w+',
                  dtype=dtype, shape=(n,)) for k, dtype in NUMERIC.items()}
    sources, stems, dirs, schemes = [], [], [], []
    smap, tmap = {}, {}
    pos = 0
    start = last = time.monotonic()
    for number, part in enumerate(parts):
        store = load_part(part['path'])
        # A slice may exclude the edit suffix: do not register its source/stem
        # IDs ahead of BOS, which would change sampler keys relative to legacy.
        used_src = np.zeros(len(store.sources), dtype=bool)
        used_stem = np.zeros(len(store.stems), dtype=bool)
        for a in range(part['start'], part['stop'], 262144):
            b = min(a + 262144, part['stop'])
            used_src[store.src[a:b]] = True
            used_stem[store.stem[a:b]] = True
        sm = np.zeros(len(store.sources), dtype=np.uint16)
        tm = np.zeros(len(store.stems), dtype=np.uint32)
        for j, name in enumerate(store.sources):
            if not used_src[j]:
                continue
            if name not in smap:
                if len(sources) >= 65536:
                    raise ValueError('Too many composite sources')
                smap[name] = len(sources)
                sources.append(name); dirs.append(store.source_dirs[j]); schemes.append(store.uri_schemes[j])
            elif (dirs[smap[name]], schemes[smap[name]]) != (store.source_dirs[j], store.uri_schemes[j]):
                raise ValueError('Conflicting source roots')
            sm[j] = smap[name]
        for j, name in enumerate(store.stems):
            if not used_stem[j]:
                continue
            if name not in tmap:
                tmap[name] = len(stems); stems.append(name)
            tm[j] = tmap[name]
        sm, tm = np.asarray(sm, dtype=np.uint16), np.asarray(tm, dtype=np.uint32)
        for a in range(part['start'], part['stop'], 262144):
            b = min(a + 262144, part['stop']); end = pos + b - a
            for key in NUMERIC:
                values = getattr(store, key)[a:b]
                columns[key][pos:end] = sm[values] if key == 'src' else tm[values] if key == 'stem' else values
            pos = end
            now = time.monotonic()
            if now - last >= 10:
                print(f'INDEX_COMPOSE numeric_only samples={pos:,}/{n:,} parts={number+1}/{len(parts)} elapsed_s={now-start:.0f}', flush=True)
                last = now
    if pos != n:
        raise ValueError('Composite row count mismatch')
    for arr in columns.values():
        arr.flush()
    meta = dict(format_version=_INDEX_FORMAT_VERSION, fingerprint=fingerprint,
                created=time.time(), storage='partitioned-v1', parts=parts,
                n_image=n_image, n_edit=n_edit, sources=sources, stems=stems,
                source_dirs=dirs, uri_schemes=schemes, stats=stats)
    (stage / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False))
    if directory.exists():
        directory.rmdir()  # Refuse to overwrite any published cache.
    os.rename(stage, directory)
    print(f'INDEX_COMPOSE done samples={n:,} seconds={time.monotonic()-start:.1f} text_bytes_copied=0', flush=True)
    return CompositeIndex(directory, meta)


def _prepare_part(task):
    """A completed directory is the resume marker; partial work is never loaded."""
    import contextlib
    import io
    import fcntl
    from types import SimpleNamespace
    from data.datasets.bos_dataset import _BosRows
    from data.datasets.stream_index import write_stream_index
    import pyarrow as pa
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    root, key, source, config = task
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    final = root / key
    with (root / (key + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (final / 'meta.json').exists():
            meta = json.loads((final / 'meta.json').read_text())
            if meta.get('fingerprint') != key:
                raise ValueError('Partition fingerprint mismatch')
            # Validate column shapes before declaring a completed part reusable.
            load_part(final)
            return str(final), meta, True
        owner = SimpleNamespace(bos_sources=[source], bos_config=config, read_stats={},
                                _cache_paths=lambda f: (root / f, None))
        with contextlib.redirect_stdout(io.StringIO()):
            write_stream_index(owner, key, _BosRows(owner), [])
        return str(final), json.loads((final / 'meta.json').read_text()), False


def prepare_bos(owner):
    # Validate duplicate TARs across the entire catalog before starting workers.
    from data.datasets.bos_dataset import _BosRows
    rows = _BosRows(owner)
    config = {k: owner.bos_config.get(k, v) for k, v in
              [('block_samples', 128), ('block_bytes', 16*2**20)]}
    root = owner.index_cache_dir / 'bos_parts_v1'
    tasks = []
    for name, digest, manifest in owner.bos_sources:
        for a in range(0, len(manifest['shards']), 64):
            m = dict(manifest, shards=manifest['shards'][a:a+64])
            key = hashlib.sha256(json.dumps([1, name, digest, m, config], sort_keys=True).encode()).hexdigest()
            tasks.append((str(root), key, (name, digest, m), config))
    workers = int(owner.bos_config.get('index_workers', 2))
    if not 1 <= workers <= 8:
        raise ValueError('bos_dataset.index_workers must be 1..8')
    results = [None] * len(tasks)
    done = reused = samples = 0
    start = last = time.monotonic()
    # Spawn prevents inheriting initialized CUDA/NCCL state. Pending queue is bounded.
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,
            mp_context=multiprocessing.get_context('spawn')) as pool:
        pending = {}; next_task = 0
        while next_task < len(tasks) or pending:
            while next_task < len(tasks) and len(pending) < workers:
                future = pool.submit(_prepare_part, tasks[next_task])
                pending[future] = next_task; next_task += 1
            completed, _ = concurrent.futures.wait(pending, timeout=10,
                return_when=concurrent.futures.FIRST_COMPLETED)
            for future in completed:
                idx = pending.pop(future)
                path, meta, hit = future.result()
                results[idx] = dict(path=path, start=0, stop=meta['n_image'])
                samples += meta['n_image']; done += 1; reused += int(hit)
                for name, stat in meta['stats'].get('image', {}).items():
                    target = owner.read_stats.setdefault('image', {}).setdefault(name, {'total':0,'shards':0})
                    for k in ('total','shards'): target[k] += stat[k]
            now = time.monotonic()
            if now-last >= 10 or done == len(tasks):
                print(f'BOS_INDEX_PARTS complete={done}/{len(tasks)} reused={reused} '
                      f'samples={samples:,}/{len(rows):,} active={len(pending)} workers={workers} '
                      f'elapsed_s={now-start:.0f}', flush=True)
                last = now
    return results, len(rows)


def load_partitioned_dataset(owner, args):
    """Keep the legacy fingerprint and row order, including the edit suffix."""
    import torch.distributed as dist
    from torch.distributed.distributed_c10d import _get_default_store
    from data.datasets.tar_database import TarParquetDataset
    fingerprint = owner._index_fingerprint(*args)
    owner.index_fingerprint = fingerprint
    distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if distributed else 0
    key = 'bos/partitioned/' + fingerprint
    if rank == 0:
        payload = owner._load_index_cache(fingerprint)
        if distributed:
            store = _get_default_store()
            store.delete_key(key + '/done')
            store.set(key + '/hit', b'1' if payload else b'0')
    # All ranks must observe this invocation's decision, not a stale store key
    # if a dataset is constructed twice in the same process group.
    if distributed:
        dist.barrier()
    if rank != 0:
        store = _get_default_store(); store.wait([key + '/hit'])
        payload = owner._load_index_cache(fingerprint, allow_fresh=True) if store.get(key + '/hit') == b'1' else None
    if payload:
        owner.read_stats = payload['stats']; return payload['store']
    # Reuse the existing PFS-only fingerprint and cache. No BOS is expanded here.
    owner._pfs_only = True
    try:
        pfs = TarParquetDataset._load_or_read_records(owner, *args)
        pfs_path = owner._cache_paths(owner.index_fingerprint)[0]
    finally:
        owner._pfs_only = False
        owner.index_fingerprint = fingerprint
    if rank == 0:
        try:
            import fcntl
            final = owner._cache_paths(fingerprint)[0]
            with final.with_suffix('.compose.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                existing = owner._load_index_cache(fingerprint, allow_fresh=True)
                if existing:
                    owner.read_stats = existing['stats']; result = existing['store']
                else:
                    parts, n_bos = prepare_bos(owner) if args[0] else ([], 0)
                    parts.insert(0, dict(path=str(pfs_path), start=0, stop=pfs.n_image))
                    if pfs.n_edit:
                        parts.append(dict(path=str(pfs_path), start=pfs.n_image, stop=len(pfs)))
                    result = compose(final, fingerprint, parts, pfs.n_image+n_bos, pfs.n_edit, owner.read_stats)
            if distributed: _get_default_store().set(key + '/done', b'ok')
            return result
        except BaseException:
            if distributed: _get_default_store().set(key + '/done', b'failed')
            raise
    store = _get_default_store(); store.wait([key + '/done'])
    if store.get(key + '/done') != b'ok':
        raise RuntimeError('Rank 0 partitioned index construction failed')
    payload = owner._load_index_cache(fingerprint, allow_fresh=True)
    if payload is None: raise RuntimeError('Published composite index unavailable')
    owner.read_stats = payload['stats']
    return payload['store']
