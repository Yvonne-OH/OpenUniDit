"""giga_pipeline part shards: one image becomes long + short caption records."""
from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
import os
import re
from pathlib import Path


SNAPSHOT_SEQUENCE = itertools.count()


def normalize_giga_config(config):
    if config is None:
        return None
    if not isinstance(config, Mapping):
        raise ValueError("giga_dataset 必须是包含 database_path 和 sources 的 mapping")
    unknown = set(config) - {"database_path", "sources", "caption_mode"}
    if unknown:
        raise ValueError(f"giga_dataset 未知配置: {sorted(unknown)}")
    root, sources = config.get("database_path"), config.get("sources")
    if not isinstance(root, str) or not root.strip():
        raise ValueError("giga_dataset.database_path 必须为非空路径")
    if (not isinstance(sources, (list, tuple)) or not sources
            or any(not isinstance(s, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/part-[0-9]{5}", s)
                   or s.split("/")[0] in (".", "..") for s in sources)):
        raise ValueError("giga_dataset.sources 必须显式列出 source/part-00000 格式的目录")
    if len(set(sources)) != len(sources):
        raise ValueError("giga_dataset.sources 不能重复")
    if config.get("caption_mode", "long_and_short") != "long_and_short":
        raise ValueError("giga_dataset.caption_mode 仅支持 long_and_short")
    return {"database_path": str(Path(root)), "sources": sorted(sources),
            "caption_mode": "long_and_short"}


def caption_pair(row):
    """Training consumes only the preprocessed top-level caption schema."""
    def text(value):
        return value if isinstance(value, str) and value.strip() else None
    return text(row.get("caption")), text(row.get("caption_medium"))


def discover_giga_shards(config):
    """Freeze one startup's completed filename pairs; ignore relay/temp files.

    Fingerprint includes names, sizes and mtimes, so same-count replacements
    invalidate the index as well. No TAR payload scan is needed at startup.
    """
    root = Path(config["database_path"])
    manifest, signatures, pending = [], {}, {}
    for source in config["sources"]:
        source_dir = root / source
        if not source_dir.is_dir():
            raise FileNotFoundError(f"giga_dataset 数据源不存在: {source_dir}")
        from data.datasets.giga_preprocess import normalized_is_current
        part = source_dir
        digest, count, incomplete = hashlib.sha256(), 0, 0
        with os.scandir(part) as it:
            entries = {e.name: e for e in it if e.name.startswith("shard-")
                       and e.name.endswith((".parquet", ".tar")) and e.is_file()}
        stems = sorted({Path(name).stem for name in entries})
        for stem in stems:
            raw, tar = entries.get(stem + ".parquet"), entries.get(stem + ".tar")
            if raw is None or tar is None:
                incomplete += 1
                continue
            rs, ts = raw.stat(), tar.stat()
            normalized = part / "parquet_train" / raw.name
            if (not rs.st_size or not ts.st_size
                    or not normalized_is_current(Path(raw.path), normalized, raw_stat=rs)):
                incomplete += 1
                continue
            ps = normalized.stat()
            digest.update(json.dumps([source, stem, rs.st_size, rs.st_mtime_ns,
                                      ps.st_size, ps.st_mtime_ns,
                                      ts.st_size, ts.st_mtime_ns]).encode())
            manifest.append((source, normalized, ts.st_size))
            count += 1
        if not count:
            raise RuntimeError(f"giga_dataset part 没有已预处理且 TAR 到齐的分片: {source_dir}; "
                               "请先运行 tools/prepare_giga_dataset.py")
        signatures[f"giga:{source}"] = [count, int(digest.hexdigest(), 16)]
        pending[source] = incomplete
    return manifest, signatures, pending


def read_giga_shard(task):
    """Read only this shard's metadata; bound Arrow memory with small batches."""
    import pyarrow.parquet as pq

    source, path, tar_size = task
    # ColumnarIndex stores ONE directory per source: namespace every part.
    source_key = f"giga_dataset/{source}"
    shard_dir = path.parent.parent
    # total/valid are training records for the existing distribution table;
    # images_* and missing/filter counts are physical image counts.
    stats = {"shards": 1, "total": 0, "valid": 0, "images_total": 0, "images_valid": 0,
             "filtered_no_image": 0, "filtered_no_caption": 0,
             "missing_long": 0, "missing_short": 0}
    pf = pq.ParquetFile(path)
    want = ("caption", "caption_medium", "w", "h", "images")
    columns = [c for c in want if c in pf.schema_arrow.names]
    records, pos = [], 0
    for batch in pf.iter_batches(batch_size=512, columns=columns):
        for row in batch.to_pylist():
            row_id = pos
            pos += 1
            stats["total"] += 2
            stats["images_total"] += 1
            images = row.get("images")
            if not isinstance(images, list) or len(images) != 1 or not isinstance(images[0], dict):
                stats["filtered_no_image"] += 1
                continue
            long, short = caption_pair(row)
            if not long or not short:
                stats["filtered_no_caption"] += 1
                stats["missing_long"] += int(not long)
                stats["missing_short"] += int(not short)
                continue
            blob = images[0]
            shard = blob.get("shard") or path.with_suffix(".tar").name
            # These migrated shards are co-located; reject stale BOS/NFS paths.
            if shard != path.with_suffix(".tar").name:
                raise ValueError(f"giga_dataset 图片 shard 与 parquet 不匹配: {path}: {shard}")
            off, size = blob.get("off"), blob.get("size")
            if (type(off) is not int or type(size) is not int or off < 0
                    or size <= 0 or off + size > tar_size):
                raise ValueError(f"giga_dataset TAR 偏移越界/传输不完整: {path}: {off}:{size}/{tar_size}")
            width, height = row.get("w"), row.get("h")
            if not width or not height or width <= 0 or height <= 0:
                raise ValueError(f"giga_dataset 无效图片尺寸: {path}: row={row_id}")
            entry = {"source": source_key, "is_edit": False,
                     "image_path": f"tar://{shard_dir}/{path.stem}/{off}:{size}",
                     "blob_off": off, "blob_size": size, "width": width, "height": height}
            for variant, caption in enumerate((long, short)):
                records.append(dict(entry, sample_id=2 * row_id + variant, caption=caption))
            stats["images_valid"] += 1
            stats["valid"] += 2
    return records, source_key, stats


def read_giga_records(manifest, pending, read_stats):
    records, stats = [], {}
    workers = max(1, min(8, int(os.environ.get("GWP_TAR_INDEX_THREADS", "8"))))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Bound in-flight results: executor.map over the entire corpus is unbounded.
        for start in range(0, len(manifest), 2 * workers):
            for rows, key, counts in pool.map(read_giga_shard, manifest[start:start + 2 * workers]):
                records.extend(rows)
                totals = stats.setdefault(key, {k: 0 for k in counts})
                for k, v in counts.items():
                    totals[k] += v
            print(f"⏳ giga_dataset 索引: {min(start + 2 * workers, len(manifest))}/{len(manifest)} shards, "
                  f"{len(records):,} caption samples", flush=True)
    read_stats.setdefault("image", {}).update(stats)
    read_stats["giga_pending_shards"] = pending
    images = sum(s["images_valid"] for s in stats.values())
    missing = sum(s["filtered_no_caption"] for s in stats.values())
    print(f"✅ giga_dataset: {images:,} images -> {len(records):,} samples (long + short); "
          f"缺 caption 对跳过 {missing:,} images; 未到齐分片 {sum(pending.values()):,}", flush=True)
    # A configured source must not silently disappear because of schema drift.
    for source in pending:
        if not stats.get(f"giga_dataset/{source}", {}).get("images_valid", 0):
            raise RuntimeError(f"giga_dataset 数据源没有有效的长短 caption 对: {source}")
    return records
