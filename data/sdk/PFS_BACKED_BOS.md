# PFS-backed optional BOS (2026-12-02)

`bos_dataset.enabled` and `bos_dataset.async_prefetch.enabled` remain false in the production YAML. With both enabled, `async_prefetch.mode: pfs_backed` selects this policy; `fixed_quota` preserves the previous async policy.

## Scheduling and budget

The planned upper bound sums independent PFS and BOS batch plans over the configured epochs, then applies gradient accumulation. BOS uses full global batches without wrapping; incomplete global tails are excluded and counted in `bos_tail_or_disabled_samples`. PFS retains its existing weighted sampler semantics, including any configured repeats; BOS failures never create additional PFS filler repeats.

A background downloader and CPU decoder prepares BOS batches. The foreground only checks a bounded decoded-batch queue. All ranks agree on the lane through a readiness collective. BOS receives slots proportional to its planned share; unavailable slots advance PFS instead. If any rank lacks a ready BOS batch, all ranks take PFS. After PFS is exhausted, a ready BOS batch may still be consumed; otherwise training ends immediately without awaiting network retries.

The background download cap defaults to two per node, one BOS decode worker per rank and a two-batch decoded queue. This removes BOS I/O waits from the foreground, but cannot eliminate shared CPU/network contention or collective overhead.

## Exact accounting and recovery

Only batches delivered for training enter the combined request ledger. Checkpoint serialization subtracts validation/text lookahead. An incomplete final gradient-accumulation window is rolled back before backward; fewer than one accumulation window can therefore remain untrained. Checkpoints preserve actual completed steps and lane request ranges. `optional_bos_step-<step>.json` reports planned steps, actual steps and per-rank unconsumed quotas. Early termination does not artificially advance LR or claim the remaining BOS samples were trained.

Changing the sampler policy changes its signature. Use a new data phase rather than silently reinterpreting an old fixed-quota cursor. Restart restores only completed consumption, not prefetched batches. If all PFS is already consumed and BOS is still unavailable, restart can end early again; remaining quotas are retained for explicit subsequent work.

Local manifest/configuration errors remain errors. A network or download failure disables optional BOS while PFS proceeds. With BOS disabled the legacy PFS path and sampler signature are unchanged.

## Validation

Eight optional-mode tests cover blackholes, HTTP 403, startup failures, exact resume, pending-batch rollback, final accumulation rollback, and real two-rank Gloo lane agreement. A real-image integration consumed eight PFS and eight BOS images with original transforms.

CPU job `bos-pfs-backed256-20261202-133346` ran 32 pods / 256 consumers on three physical hosts, using real PFS reads, image decode and resizing. Each consumer processed 128 PFS images, paced at eight images per 1.5 seconds. This is a supply test, not 256-GPU training.

| Case | Supply images/s | Slowest consumer | Max cumulative foreground fetch wait | Remaining BOS batches |
|---|---:|---:|---:|---:|
| PFS only | 1361.68 | 24.064 s | 44.62 ms | 0 |
| BOS blackhole + PFS backing | 1362.93 | 24.042 s | 37.70 ms | 1024 |

Both cases consumed 32,768 PFS images with no duplicate or excess sample requests. The blackhole case generated 585 real HTTP attempts against a deliberately stalled local fixture, consumed zero BOS images, and retained all 1,024 planned BOS batches. It did not stall PFS. This bounded, paced run does not establish long-duration Internet performance or maximum supply bandwidth. Cases ran sequentially without flushing PFS/OS caches; startup latency is not an unbiased performance comparison.
