# Node-shared optional BOS cache

Enable `dataset.bos_dataset.async_prefetch.node_shared_cache: true` to use the
node cache coordinator. The main BOS switch remains independently controlled.
The current training configuration keeps BOS disabled pending a matched GPU A/B.

Architecture:

- Rank prefetch clients submit whole-batch block reservations to one node ledger.
- `cache_bytes` is the node's shared payload capacity, not capacity per rank.
- Duplicate block identities count once toward the ledger's capacity.
- Per-block node locks coalesce downloads; the node admission semaphore limits
  actual GET concurrency. There is no new daemon: existing background clients
  execute the coordinated requests. Network workers still exist per rank.
- Ready bytes reside once in `shared-v1`. Rank-owned hard links pin these blocks
  through decode. Releasing one rank cannot invalidate another rank's reference.
- Eviction removes only unreserved, unpinned shared blocks. Dead owners' pins
  are reclaimable using their owner lock. A complete batch is reserved atomically,
  preventing several ranks from holding incomplete batches that cannot finish.
- Decode remains per-rank. Only decoded ready batches are exposed to training;
  unavailable BOS leaves the PFS fallback and finite consumption ledger unchanged.

Requests require all ranks to have a ready batch before choosing the BOS lane.
This design does not remove that distributed readiness requirement. Shared
cache reduces duplicate transfers and capacity fragmentation; it does not prove
that GPU throughput is unaffected. CPU/lock/IO contention still needs measurement.

Validation in isolated source snapshot: multi-process duplicate requests produced
one read and shared hard links; node budget rejection was atomic; release retained
other readers' bytes. Existing async/PFS tests and node-mode exact-resume tests
passed. Full training enabled/disabled throughput comparison has not been run.
