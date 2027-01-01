# BOS per-step INFO telemetry

At startup each rank prints `========== BOS DATA ENABLED ... ==========` or `BOS DATA DISABLED / PFS_ONLY`. This occurs before model and index loading. BOS-enabled training prints one `DATA_IO step=... rank=... BOS=ENABLED` line after every completed optimizer update, independent of `log_every` and diagnostics frequency.

- `pfs_samples_s`, `bos_samples_s`: actual samples in the completed accumulation window / update wall time, per rank. Each caption is one sample. Lookahead and prefetched untrained batches are excluded.
- `pfs_logical_mib_s`, `bos_logical_mib_s`: encoded image bytes referenced by those samples / update wall time. Long/short captions can reference the same bytes twice. These are logical consumption rates, NOT physical disk or network bandwidth.
- `bos_cache_fill_mib_s`: completed block bytes during the update / wall time, NOT raw wire bandwidth; failed partial transfers/retries are not counted. Unsupported/synchronous paths report null.
- PFS: warmed batches, approximate worker-result queue depth and outstanding tasks. Queue depth does not include every worker/IPC stage; null means unavailable, not empty.
- BOS: decoded queue depth/capacity, main-thread pending batch, dispatch pending batches, ready blocks, reserved cache MiB/capacity, active download, retry count, background error and remaining lane quotas. Reserved cache includes downloading blocks and is not a disk usage scan.

No remote I/O, GPU tensor read, new collective, or waiting for ready data is introduced by logging. Metrics are rank-local snapshots, not cluster totals. Each rank logs to its existing console; rank0 also uses the existing train.log handler. Disabled BOS retains only a startup marker, not per-step telemetry work.
