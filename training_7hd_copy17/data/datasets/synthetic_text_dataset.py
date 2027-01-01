"""Expand full-image multilingual captions into independently sampled records."""
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
import os
from pathlib import Path
import re

SNAPSHOT_SEQUENCE = itertools.count()
CAPTION_FIELDS = ("caption", "caption_zh", "caption_native")


def normalize_synthetic_text_config(config):
    if config is None:
        return None
    if not isinstance(config, Mapping):
        raise ValueError("synthetic_text_dataset 必须是 mapping")
    unknown = set(config) - {"database_path", "sources", "caption_fields", "deduplicate_captions"}
    if unknown:
        raise ValueError(f"synthetic_text_dataset 未知配置: {sorted(unknown)}")
    root, sources = config.get("database_path"), config.get("sources")
    if not isinstance(root, str) or not root.strip():
        raise ValueError("synthetic_text_dataset.database_path 必须为非空路径")
    if (not isinstance(sources, (list, tuple)) or not sources
            or any(not isinstance(s, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", s)
                   or s in (".", "..") for s in sources) or len(set(sources)) != len(sources)):
        raise ValueError("synthetic_text_dataset.sources 必须是不重复的源目录名称")
    fields = config.get("caption_fields", list(CAPTION_FIELDS))
    if (not isinstance(fields, (list, tuple)) or not fields
            or any(f not in CAPTION_FIELDS for f in fields) or len(set(fields)) != len(fields)):
        raise ValueError(f"caption_fields 只支持完整图片描述: {CAPTION_FIELDS}")
    dedup = config.get("deduplicate_captions", True)
    if type(dedup) is not bool:
        raise ValueError("deduplicate_captions 必须为 bool")
    return dict(database_path=str(Path(root)), sources=sorted(sources),
                caption_fields=list(fields), deduplicate_captions=dedup)


def caption_variants(row, config):
    seen, result = set(), []
    for slot, field in enumerate(config["caption_fields"]):
        value = row.get(field)
        if not isinstance(value, str) or not value.strip() or value.strip() in ("[]", "{}", "null"):
            continue
        value = value.strip()
        if config["deduplicate_captions"] and value in seen:
            continue
        seen.add(value)
        result.append((slot, value))
    return result


def discover_synthetic_text_shards(config):
    """Snapshot completed pairs; metadata replacement invalidates the index."""
    manifest, signatures, pending = [], {}, {}
    for source in config["sources"]:
        directory = Path(config["database_path"]) / source
        if not directory.is_dir() or not (directory / "parquet").is_dir():
            raise FileNotFoundError(f"synthetic_text_dataset 缺少数据源/parquet: {directory}")
        with os.scandir(directory) as it:
            tars = {e.name[:-4]: e for e in it if e.name.startswith("shard-")
                    and e.name.endswith(".tar") and e.is_file()}
        with os.scandir(directory / "parquet") as it:
            parquets = {e.name[:-8]: e for e in it if e.name.startswith("shard-")
                        and e.name.endswith(".parquet") and e.is_file()}
        digest, count, incomplete = hashlib.sha256(), 0, 0
        for stem in sorted(tars.keys() | parquets.keys()):
            tar, pq = tars.get(stem), parquets.get(stem)
            if tar is None or pq is None:
                incomplete += 1
                continue
            ts, ps = tar.stat(), pq.stat()
            if not ts.st_size or not ps.st_size:
                incomplete += 1
                continue
            digest.update(json.dumps([source, stem, ts.st_size, ts.st_mtime_ns,
                                      ps.st_size, ps.st_mtime_ns]).encode())
            manifest.append((source, Path(pq.path), ts.st_size, config))
            count += 1
        if not count:
            raise RuntimeError(f"synthetic_text_dataset 没有到齐的 TAR/Parquet: {directory}")
        signatures[f"synthetic_text:{source}"] = [count, int(digest.hexdigest(), 16)]
        pending[source] = incomplete
    return manifest, signatures, pending


def read_synthetic_text_shard(task):
    import pyarrow.parquet as pq

    source, path, tar_size, config = task
    key = f"synthetic_text_dataset/{source}"
    stats = dict(shards=1, total=0, valid=0, images_total=0, images_valid=0,
                 filtered_no_caption=0, filtered_no_image=0, duplicates_removed=0)
    pf = pq.ParquetFile(path)
    fields = config["caption_fields"]
    if not set(fields).intersection(pf.schema_arrow.names):
        raise ValueError(f"synthetic_text_dataset 没有配置的 caption 列: {path}")
    columns = [f for f in [*fields, "w", "h", "images"] if f in pf.schema_arrow.names]
    records, row_id = [], 0
    for batch in pf.iter_batches(batch_size=512, columns=columns):
        for row in batch.to_pylist():
            base_id = row_id * len(fields)
            row_id += 1
            stats["images_total"] += 1
            variants = caption_variants(row, config)
            raw = caption_variants(row, dict(config, deduplicate_captions=False))
            stats["total"] += len(raw)
            stats["duplicates_removed"] += len(raw) - len(variants)
            if not variants:
                stats["filtered_no_caption"] += 1
                continue
            images = row.get("images")
            if not isinstance(images, list) or len(images) != 1 or not isinstance(images[0], dict):
                stats["filtered_no_image"] += 1
                continue
            blob = images[0]
            if blob.get("shard") != path.with_suffix(".tar").name:
                raise ValueError(f"synthetic_text_dataset shard 不匹配: {path}")
            off, size = blob.get("off"), blob.get("size")
            if type(off) is not int or type(size) is not int or off < 0 or size <= 0 or off + size > tar_size:
                raise ValueError(f"synthetic_text_dataset TAR 偏移越界: {path}: {off}:{size}/{tar_size}")
            w, h = row.get("w"), row.get("h")
            if type(w) is not int or type(h) is not int or w <= 0 or h <= 0:
                raise ValueError(f"synthetic_text_dataset 无效图片尺寸: {path}: row={row_id - 1}")
            entry = dict(source=key, is_edit=False, width=w, height=h, blob_off=off, blob_size=size,
                         image_path=f"tar://{path.parent.parent}/{path.stem}/{off}:{size}")
            records.extend(dict(entry, sample_id=base_id + slot, caption=caption) for slot, caption in variants)
            stats["images_valid"] += 1
            stats["valid"] += len(variants)
    return records, key, stats


def read_synthetic_text_records(manifest, pending, read_stats):
    records, stats = [], {}
    workers = max(1, min(8, int(os.environ.get("GWP_TAR_INDEX_THREADS", "8"))))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(manifest), 2 * workers):
            for rows, key, counts in pool.map(read_synthetic_text_shard, manifest[start:start + 2 * workers]):
                records.extend(rows)
                totals = stats.setdefault(key, {k: 0 for k in counts})
                for k, v in counts.items():
                    totals[k] += v
            print(f"⏳ synthetic_text_dataset 索引: {min(start + 2 * workers, len(manifest))}/{len(manifest)} shards, "
                  f"{len(records):,} caption samples", flush=True)
    for source in pending:
        if not stats.get(f"synthetic_text_dataset/{source}", {}).get("images_valid", 0):
            raise RuntimeError(f"synthetic_text_dataset 数据源没有有效 caption: {source}")
    read_stats.setdefault("image", {}).update(stats)
    read_stats["synthetic_text_pending_shards"] = pending
    print(f"✅ synthetic_text_dataset: {sum(s['images_valid'] for s in stats.values()):,} images -> "
          f"{len(records):,} samples; 未到齐分片 {sum(pending.values()):,}", flush=True)
    return records
