# BOS restartable training indexes (2026-12-02)

When BOS is enabled and t2i append is disabled, startup reuses the exact PFS-only
fingerprint and builds BOS columnar partitions of up to 64 TAR shards each.
`bos_dataset.index_workers` defaults to 2 (allowed 1–8). Completed partitions are
immutable and atomically published. An interrupted build resumes at partition
granularity. A changed manifest digest or block/caption configuration creates new
partition identities; cache entries from a different catalog are not trusted.

The combined index stores contiguous numeric columns for existing samplers but
references partition caption/metadata files. It never copies those text files.
Workers keep at most eight partition stores open, with lazy mmap access. The
legacy sample order, IDs, long/short expansion and source/stem IDs are preserved.
Existing completed monolithic caches and runtime bucket caches remain readable
under the same fingerprint. No cache files or raw datasets are deleted.

Progress phases are PFS cache loading, `BOS_INDEX_PARTS` (complete/reused/active,
caption counts, workers, elapsed time), and `INDEX_COMPOSE` (numeric-only counts).
Failed partitions do not publish meta.json. Completed partitions are reused after
retry. Partial old monolithic builds cannot be resumed by this implementation.

BOS disabled: original TarParquetDataset path is unchanged. t2i append enabled:
the legacy ordered streaming path remains in use, with an explicit log message.
The full composite index and partitions must remain available at their recorded
absolute paths. Deleting a referenced cache invalidates the composite index.

## Offline CPU preparation

Run from repository root in the training environment (no torchrun/GPU needed):

```bash
PYTHONPATH=. python tools/bos_manifests/prepare_training_index.py \
  --config configs/stage_1_5b_qwen35_9b_tar.yaml --workers 2
```

This uses the YAML index_cache_dir and builds BOS partitions only. PFS cache
loading and final numeric composition occur on normal training startup. Do not
start redundant full preparation while an old full build is still running.

## Validation

64 real normalized parquet shards, 524,288 caption samples, same source order:

| Path | Build and composition |
| --- | ---: |
| Previous serial streaming writer | 13.30 s |
| Partitioned, one worker | 17.92 s |
| Partitioned, two workers | 11.21 s |

Two-worker time was 15.7% shorter in this bounded test. This is not a full-data
speed guarantee: tests ran sequentially, page cache was not flushed, and the
training index build was running concurrently. A 16-shard test was slower on
cold startup due to worker startup overhead. Every row (including captions,
metadata and identities) and key numeric columns matched the serial reference.
Loading the completed 64-shard composite alone took about 0.025 s; this excludes
fingerprinting, distributed coordination and bucket initialization.

Tests cover mixed source/stem remapping, edit suffix ordering, failed partition
retry, reuse without row conversion, bounded open stores, and two-rank Gloo build
and cache-hit coordination. These are CPU index tests, not a full GPU training run.

The current YAML's PFS fingerprint was verified as
8d382ad38ff4383087c0b43b40121851fc726b20d3f7a0136610f1613bdec296:
127,236,537 image records already cached and reusable.
