# BOS source expansion — 2026-12-02

Training YAML keeps only `name` and `manifest` per source. Manifest checksums are cache sidecars (`<manifest>.sha256`), not YAML fields. Legacy inline SHA fields remain readable.

Offline preparation reads each remote Parquet and verifies a single-image TAR reference, byte bounds, positive dimensions, image digest syntax, and nonempty long/short captions. Short captions nested in metadata_json are normalized before training. The existing TARs remain unchanged: normalized local Parquet files contain only training metadata and reuse the same BOS image byte ranges. This is not a full TAR content/hash scan; the separate 50-image audit verified image hashes.

Every image expands into two separately identified training rows under `caption_mode: long_and_short`, even when the two texts happen to be equal. Both share the same image bytes and block cache identity. Block sizes continue to count physical images, before caption expansion. Missing captions, invalid ranges or corrupt normalized metadata fail explicitly; they are never silently replaced.

The six new sources use only fixed4096 production/history snapshots. Corresponding original small-shard directories are excluded. No cross-source or PFS-vs-BOS image-content deduplication has been claimed. The old two Taisu sources keep their original selected image offsets rather than expanding to their whole directories.

Full processing includes 38,923 shards. Check `expanded_20261202/errors.json`, `publication.json` and `COMPLETE.json` in the manifest cache for final status. Do not enable BOS until these show successful publication. The configuration remains disabled after publication, and max_length stays 640.

Preparation checkpoints each normalized Parquet and receipt; rerunning reuses completed shards. `tools/bos_manifests/prepare_expanded_20261202.py` is a dated operational script tied to the saved inventory snapshot `/tmp/bos-structure-inventory.json`. Archive that snapshot with the run before reproducing it elsewhere. Training itself performs no online metadata discovery or normalization.
