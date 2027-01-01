"""Opt-in immutable BOS manifest rows mixed into the existing TAR index."""
import fcntl
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from data.datasets.tar_database import TarParquetDataset
from data.sdk.limits import MAX_IMAGE_BYTES


_CAPTION_FIELDS = {
    'long': (('long', 'caption'),),
    'long_and_short': (('long', 'caption'), ('short', 'caption_medium')),
    'long_and_structured': (('long', 'caption'), ('structured', 'caption_structured')),
    'multilingual': (('en', 'caption'), ('zh', 'caption_zh'), ('native', 'caption_native')),
}


def enabled(cfg):
    value = (cfg or {}).get('enabled', False)
    if type(value) is not bool:
        raise ValueError('bos_dataset.enabled must be bool')
    return value


def _checked_manifest(path, expected=None):
    path = Path(path)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is None:
        expected = path.with_name(path.name + '.sha256').read_text().strip()
    if digest != expected:
        raise ValueError(f'BOS manifest digest mismatch: {path.name}')
    return digest, json.loads(raw)


def _select_batches(path):
    import yaml

    path = Path(path)
    selection = yaml.safe_load(path.read_text())
    parts = selection['parts']
    if not isinstance(parts, list) or not parts or not all(isinstance(p, str) for p in parts):
        raise ValueError('BOS batch selection requires a nonempty list of part names')
    if len(parts) != len(set(parts)):
        raise ValueError('Duplicate part in BOS batch selection')
    catalog_path = path.parent / selection['catalog']
    _, catalog = _checked_manifest(catalog_path)
    digest, manifest = _checked_manifest(catalog_path.parent / catalog['manifest'])
    if digest != catalog['manifest_sha256']:
        raise ValueError('BOS batch catalog refers to a different manifest version')
    registered = catalog['parts']
    selected = set()
    for part in parts:
        if part not in registered:
            raise ValueError(f'Unknown BOS batch: {part}')
        selected.update(registered[part]['tar_keys'])
    shards = manifest['shards']
    available = {shard['key'] for shard in shards}
    if len(available) != len(shards) or not selected or not selected <= available:
        raise ValueError('BOS batch selection contains invalid TAR keys')
    if selected != available:
        # Retain the original order and make equivalent selections share a
        # cache key, including selections that contain aliases for a TAR.
        kept = [shard for shard in shards if shard['key'] in selected]
        identity = json.dumps([digest, [shard['key'] for shard in kept]])
        digest = hashlib.sha256(identity.encode()).hexdigest()
        manifest = dict(manifest, shards=kept)
    return digest, manifest


def load_sources(cfg):
    sources = cfg.get('sources', [])
    if not sources:
        raise ValueError('Enabled BOS dataset needs explicit sources')
    result = []
    names = set()
    for source in sources:
        name = source['name']
        if name in names:
            raise ValueError('Duplicate BOS source name')
        names.add(name)
        active = source.get('enabled', True)
        if type(active) is not bool:
            raise ValueError(f'BOS source enabled must be bool: {name}')
        if not active:
            continue
        if 'batch_selection' in source:
            if 'manifest' in source or 'sha256' in source:
                raise ValueError(f'Use only batch_selection for BOS source {name}')
            digest, manifest = _select_batches(source['batch_selection'])
        else:
            digest, manifest = _checked_manifest(source['manifest'], source.get('sha256'))
        if not manifest.get('shards'):
            raise ValueError('BOS source manifest has no shards')
        mode = source.get('caption_mode', cfg.get('caption_mode', 'long'))
        if mode not in _CAPTION_FIELDS:
            raise ValueError(f'Invalid BOS caption_mode for source {name}')
        manifest['_caption_mode'] = mode
        result.append((name, digest, manifest))
    if not result:
        raise ValueError('No active BOS sources. Set bos_dataset.enabled to false to use PFS only.')
    return result


def shard_rows(shard):
    if 'rows_parquet' not in shard:
        return shard['rows']
    import pyarrow.parquet as pq
    path = Path(shard['rows_parquet'])
    # Offline preparation is mandatory: never fetch metadata over the network
    # from the training worker or silently accept an incomplete source.
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != shard['rows_sha256']:
        raise ValueError('BOS normalized parquet digest mismatch')
    import io
    rows = pq.read_table(io.BytesIO(raw)).to_pylist()
    if len(rows) != shard['images']:
        raise ValueError('BOS normalized parquet row count mismatch')
    return rows


def build_rows(sources, block_samples=128, block_bytes=16*2**20):
    """Stable sample identities; each source parent has its own columnar URI root."""
    records = []
    seen = set()
    for name, digest, manifest in sources:
        fields = _CAPTION_FIELDS[manifest.get('_caption_mode', 'long')]
        for shard in manifest['shards']:
            bucket, key = shard['bucket'], shard['key']
            if not key.endswith('.tar'):
                raise ValueError('BOS training source must be a TAR')
            root, stem = (bucket+'/'+key[:-4]).rsplit('/', 1)
            source = 'bos:' + name + ':' + hashlib.sha256(root.encode()).hexdigest()[:12]
            blocks = []
            block = []
            for row in sorted(shard_rows(shard), key=lambda r: r['off']):
                if block and (len(block) >= block_samples or row['off']+row['size']-block[0]['off'] > block_bytes):
                    blocks.append(block); block=[]
                if (row['off'] < 0 or row['size'] <= 0 or row['size'] > MAX_IMAGE_BYTES
                        or ('tar_size' in shard and row['off'] + row['size'] > shard['tar_size'])):
                    raise ValueError(f'Invalid BOS image range source={name} key={key} '
                                     f'offset={row["off"]} size={row["size"]} '
                                     f'tar_size={shard.get("tar_size")} limit={MAX_IMAGE_BYTES}')
                block.append(row)
            if block: blocks.append(block)
            for block in blocks:
                start=block[0]['off']; size=block[-1]['off']+block[-1]['size']-start
                for row in block:
                    for variant, field in fields:
                        caption = row.get(field)
                        if not isinstance(caption, str) or not caption.strip():
                            raise ValueError(f'BOS source {name} requires normalized {field}')
                        ident=(bucket,key,row['off'],caption) if len(fields) == 1 else (bucket,key,row['off'],variant,caption)
                        if ident in seen:
                            raise ValueError('Duplicate BOS sample across source manifests')
                        seen.add(ident)
                        if len(row['sha256']) != 64 or min(row['w'],row['h']) <= 0:
                            raise ValueError('BOS row needs sha256, caption and dimensions')
                        sample_id=int.from_bytes(hashlib.sha256(json.dumps(ident).encode()).digest()[:8],'big') & ((1<<63)-1)
                        records.append(dict(sample_id=sample_id,source=source,is_edit=False,
                            image_path=f'bostar://{root}/{stem}/{row["off"]}:{row["size"]}',
                            blob_off=row['off'],blob_size=row['size'],width=row['w'],height=row['h'],caption=caption,
                            metadata={'bos':{'bucket':bucket,'key':key,'offset':row['off'],'size':row['size'],
                                'sha256':row['sha256'],'manifest_sha256':digest,'block_offset':start,'block_size':size}}))
    return records


def _stable_bucket_csr(ids, groups, progress=None):
    """Place row IDs in their small integer buckets in original row order."""
    chunk_size = 2**20
    counts = np.zeros(groups, dtype=np.int64)
    if progress is not None:
        progress.set_postfix_str("计数", refresh=False)
    for start in range(0, len(ids), chunk_size):
        chunk = ids[start:start + chunk_size]
        counts += np.bincount(chunk, minlength=groups)
        if progress is not None:
            progress.update(len(chunk))
    offsets = np.empty(groups + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    values = np.empty(len(ids), dtype=np.int32)
    cursors = offsets[:-1].copy()
    populated = np.flatnonzero(counts).tolist()
    if progress is not None:
        progress.set_postfix_str("稳定分组", refresh=False)
    for start in range(0, len(ids), chunk_size):
        chunk = ids[start:start + chunk_size]
        for group in populated:
            rows = np.flatnonzero(chunk == group)
            rows += start
            end = cursors[group] + len(rows)
            values[cursors[group]:end] = rows
            cursors[group] = end
        if progress is not None:
            progress.update(len(chunk))
    return offsets, values


class BosMixedTarDataset(TarParquetDataset):
    def __init__(self, *args, bos_dataset, **kwargs):
        from data.sdk.resilient import validate_runtime
        self.bos_config = dict(bos_dataset)
        from data.datasets.large185 import LargeImages
        import os
        from data.datasets.reserve185 import Reserve
        self.reserve185 = Reserve(self.bos_config.pop("reserve185"),int(os.environ.get('RANK','0')))
        self.large_images = LargeImages(self.bos_config.pop('large_images_185'))
        validate_runtime(self.bos_config)
        if kwargs.get('freeze_index_signature'):
            raise ValueError('Enable BOS in a new mutable index; frozen PFS-only indices cannot be mixed')
        self.bos_sources = load_sources(self.bos_config)
        super().__init__(*args, **kwargs)
        # Metadata manifests are only needed while constructing/loading the index.
        self.bos_sources = None

    def _build_bucket_index(self, index_store, max_samples, max_edit_samples, edit_ratio):
        runtime_dir = self._runtime_cache_dir(max_samples, max_edit_samples, edit_ratio)
        if self._load_runtime_cache(runtime_dir, index_store):
            return
        runtime_dir.mkdir(parents=True, exist_ok=True)
        with (runtime_dir / ".build.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"BOS_RUNTIME_INDEX_WAIT {runtime_dir}", flush=True)
                fcntl.flock(lock, fcntl.LOCK_EX)
            if self._load_runtime_cache(runtime_dir, index_store):
                return
            print(f"BOS_RUNTIME_INDEX_BUILD {runtime_dir}", flush=True)
            super()._build_bucket_index(index_store, max_samples, max_edit_samples, edit_ratio)

    def _group_indices_mmap(self, runtime_dir, name, ids, groups):
        from tqdm.auto import tqdm

        label = "分辨率索引" if name == "bucket" else "训练模式索引"
        with tqdm(desc=f"BOS {label}", total=2 * len(ids), unit="行", unit_scale=True,
                  mininterval=2, dynamic_ncols=True) as progress:
            offsets, values = _stable_bucket_csr(ids, groups, progress)
        offsets = self._ensure_mmap_array(runtime_dir / f"{name}_off.npy", offsets)
        values = self._ensure_mmap_array(runtime_dir / f"{name}_vals.npy", values)
        return offsets, values

    def _index_fingerprint(self, *args, **kwargs):
        base=super()._index_fingerprint(*args, **kwargs)
        if getattr(self, '_pfs_only', False):
            return base
        spec={'base':base,'bos_version':1,'sources':[(n,d) for n,d,_ in self.bos_sources],
              'caption_mode':self.bos_config.get('caption_mode','long'),
              'block_samples':self.bos_config.get('block_samples',128),'block_bytes':self.bos_config.get('block_bytes',16*2**20)}
        overrides = [(name, m['_caption_mode']) for name, _, m in self.bos_sources
                     if m['_caption_mode'] != spec['caption_mode']]
        if overrides:
            spec['source_caption_modes'] = overrides
        fp=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
        if fp!='f36754c2d512d7e38a0a77d492be10c9943ede2ecaa259522097885e872725e9':
            raise ValueError("Source selection differs from the prepared 185 cache")
        return fp

    def _read_parquet(self, path, sources, is_edit, lmdb_root, limit=None, t2i=False):
        rows=super()._read_parquet(path,sources,is_edit,lmdb_root,limit,t2i)
        if not is_edit and not t2i and not getattr(self, '_pfs_only', False):
            return _CombinedRows(rows, _BosRows(self))
        return rows

    def _load_or_read_records(self, image_enabled, edit_enabled, max_samples,
                              max_edit_samples, edit_database_path):
        # The legacy layout inserts BOS before the appended t2i rows. Keep that
        # path until the t2i boundary is persisted separately in PFS cache metadata.
        if self.t2i_edit_database_path and self.t2i_edit_sources_t2i_mode:
            print('BOS_INDEX: t2i append enabled; using legacy ordered streaming path', flush=True)
            return super()._load_or_read_records(image_enabled, edit_enabled,
                max_samples, max_edit_samples, edit_database_path)
        from data.datasets.partitioned_index import load_partitioned_dataset
        return load_partitioned_dataset(self, (image_enabled, edit_enabled,
            max_samples, max_edit_samples, edit_database_path))

    def _write_index_cache(self, fingerprint, records, edits):
        from data.datasets.stream_index import write_stream_index
        return write_stream_index(self, fingerprint, records, edits)

    def bos_prefetch_specs(self, indices):
        specs = []
        for index in indices:
            idx = index[0] if isinstance(index, tuple) else index
            if int(idx) in self.large_images.rows:
                continue
            row = self.records[int(idx)]
            if row['image_path'].startswith('bostar://'):
                specs.append(dict(row['metadata']['bos']))
        return specs

    def __getitem__(self, index):
        if isinstance(index,tuple) and len(index)==3 and index[0]=='reserve185':
            from data.datasets.video_decode import MediaInvalidInputError
            raise MediaInvalidInputError('unavailable BOS row '+str(index[1]))
        idx, target = index if isinstance(index,tuple) else (index,None)
        if self.bos_config.get('cache_only', False):
            if target is not None:raise ValueError('no bucket override in fixed plan')
            return self._load_item(int(idx))
        record=dict(self.records[int(idx)])
        if not record['image_path'].startswith('bostar://'):
            return super().__getitem__(index)
        return self._load_item(int(idx), bucket_override=target)

    def _load_item(self, index, deadline=None, context="", bucket_override=None):
        record=dict(self.records[int(index)])
        if int(index) in self.large_images.rows:
            import numpy as np
            bucket=bucket_override or record['bucket']
            pixels=self.large_images.load(int(index),record,bucket,self.preprocess_style)
            record['pixel_values']=pixels.astype(np.float32)/127.5-1
            record['bucket']=bucket
            return record
        if not record['image_path'].startswith('bostar://'):
            return super()._load_item(index, deadline, context, bucket_override)
        # Dispatch also covers a BOS candidate selected by the existing PFS
        # fallback loop. Never pass a bare BOS URI to the local TAR decoder.
        # Never substitute a BOS error with a random PFS sample. The trainer
        # coordinates fatal status across ranks before entering backward.
        from data.datasets.video_decode import decode_isolated, MediaExecutorBugError
        from data.datasets.image_database import parse_bucket
        import numpy as np
        bucket=bucket_override or record['bucket']
        width,height=parse_bucket(bucket)
        spec=dict(record['metadata']['bos'],runtime={k:v for k,v in self.bos_config.items() if k!='sources'})
        timeout=float(self.bos_config.get('sample_deadline_seconds',45))
        if deadline is not None:
            timeout=min(timeout,deadline-time.monotonic())
        try:
            pixels=decode_isolated(dict(kind='images',path=record['image_path'],width=width,height=height,
                style=self.preprocess_style,bos=spec),timeout,
                f'bos sample={record["sample_id"]}')
        except Exception as exc:
            from data.datasets.reserve185 import RECOVERABLE
            if isinstance(exc,RECOVERABLE):raise
            raise MediaExecutorBugError(f'BOS sample failed index={int(index)} bucket={bucket} '
                                        f'after bounded recovery ({type(exc).__name__}); no sample substitution') from None
        record['pixel_values']=pixels[0].astype(np.float32)/127.5-1
        record['bucket']=bucket
        return record


class _CombinedRows:
    def __init__(self,*parts):self.parts=parts
    def __len__(self):return sum(len(p) for p in self.parts)
    def __iter__(self):
        for p in self.parts:yield from p
    def __add__(self,other):return _CombinedRows(self,other)


class _BosRows:
    def __init__(self,owner):
        self.owner=owner;self.total=0;seen=set();self.shards=0
        for name,digest,m in owner.bos_sources:
            factor=len(_CAPTION_FIELDS[m.get('_caption_mode', 'long')])
            for shard in m['shards']:
                key=(shard['bucket'],shard['key'])
                if key in seen:raise ValueError('Duplicate BOS TAR across source manifests')
                seen.add(key);self.shards+=1
                self.total+=factor*(shard['images'] if 'rows_parquet' in shard else len(shard['rows']))
    def __len__(self):return self.total
    def __iter__(self):
        done=count=0;start=last=time.monotonic()
        print(f'BOS_INDEX_READ start shards={self.shards:,} caption_samples={self.total:,}; bounded shard expansion',flush=True)
        for name,digest,m in self.owner.bos_sources:
            for shard in m['shards']:
                rows=build_rows([(name,digest,dict(m,shards=[shard]))],self.owner.bos_config.get('block_samples',128),self.owner.bos_config.get('block_bytes',16*2**20))
                for row in rows:
                    stat=self.owner.read_stats.setdefault('image',{}).setdefault(row['source'],{'total':0,'shards':0})
                    stat['total']+=1
                    yield row
                if rows:stat['shards']+=1
                done+=1;count+=len(rows);now=time.monotonic()
                if now-last>=10 or done==self.shards:
                    print(f'BOS_INDEX_READ shards={done:,}/{self.shards:,} samples={count:,}/{self.total:,} elapsed_s={now-start:.0f} source={name}',flush=True);last=now
