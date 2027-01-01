# Node scheduler for optional BOS

With `dataset.bos_dataset.enabled: true` and async mode `pfs_backed`,
`node_shared_cache` defaults to true. Keep `cache_dir` on a node-local
filesystem. `cache_bytes` limits published payload bytes for the node and
`download_concurrency_per_node` sizes the node's shared worker pool.

For a columnar dataset, one low-priority CPU process per node builds the BOS
epoch order. Ranks map the published numeric arrays read-only. The epoch seed,
bucket assignment and request offsets match the previous sampler. Training
continues on PFS while this planner runs. Its local files use approximately
four bytes per retained row ID on datasets that fit in int32, plus batch-order
IDs. Temporary snapshot space is checked before a new plan is built.

Rank dispatchers reserve whole batches and post block requests to private
mailboxes. One scheduler per job on each node dispatches requests across ranks.
Duplicate blocks share one download and one retained payload. Each rank holds a
hard link while its own background decoder reads the block. The scheduler
bounds concurrent downloads and stops when its clients exit. Cache reservation
contention is retried in the dispatcher. A burst of endpoint failures opens
one breaker per node. The scheduler keeps its heartbeat, waits with jitter,
then sends one probe before restoring concurrency. HTTP 401/403 also discard
the worker's cached credentials before another request.

A training rank takes a decoded BOS batch when it has one and its usage is
within quota. Otherwise it uses the PFS loader immediately. There is no BOS
readiness collective. Existing training collectives still synchronize failures
and normalize by the actual global sample count.

At the tail, a rank with no PFS or decoded BOS left executes a synthetic input
with zero loss until the other ranks finish. Padding uses no dataset quota and
is excluded from sample metrics and checkpoints. Training ends when there are
no usable batches on any rank, subject to the planned step limit. The per-rank
cursor records only delivered real requests. A missing TAR, invalid byte
range, checksum mismatch, or tagged cache-only decode error defers that
request for this run. Healthy BOS requests continue. A failed BOS producer
restarts with capped exponential backoff, retaining its decoded queue and
restarting at its private handoff cursor.

Deferred requests remain unconsumed and are eligible after an exact
checkpoint restart. The BOS producer observes decoder crashes without
raising an asynchronous worker error on the training thread.

`DATA_IO` reports `bos_download_scheduler`, local cache and decode watermarks,
PFS/BOS consumption, cache contention, and `bos_tail_padding_batches`.
A download marked active on a rank can be queued in the node scheduler.

`BOS_PLAN_START` and `BOS_PLAN_READY` identify planner activity. For updates that
take at least five seconds, `SLOW_STEP` records per-rank loader and synchronization
wall time, host and CUDA phase times, and microbatch shapes. This uses the existing
training synchronization. CUDA timings that are still pending are marked.
