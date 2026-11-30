"""Dual-caption records, nested TAR URIs, cache invalidation and legacy parity."""
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from data.datasets.giga_dataset import (caption_pair, discover_giga_shards,
                                       normalize_giga_config, read_giga_shard)
from data.datasets.giga_preprocess import prepare_one, extract_caption_pair, normalized_is_current
from data.datasets.image_database import LmdbParquetDataset
from data.datasets.tar_database import TarParquetDataset
from data.lmdb_dataset import GigaLMDBDataset


class GigaDatasetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.images = self.root / "images"
        self.giga = self.root / "giga"
        self.make_shard(self.images / "photo", standard=True)
        self.make_shard(self.giga / "source" / "part-00000")
        self.make_shard(self.giga / "source" / "part-00001", nested=True)
        self.config = {"database_path": str(self.giga), "sources": ["source/part-00000", "source/part-00001"],
                       "caption_mode": "long_and_short"}
        self.args = dict(database_path=str(self.images), sources=["photo"],
                         buckets=["256x256"], index_cache_dir=str(self.root / "cache"))

    def tearDown(self):
        self.tmp.cleanup()

    def make_shard(self, part, standard=False, nested=False):
        part.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        Image.new("RGB", (384, 384), "red" if nested else "blue").save(buf, format="JPEG")
        payload = buf.getvalue()
        with tarfile.open(part / "shard-00000.tar", "w") as tf:
            info = tarfile.TarInfo("image.jpg")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
        row = {"caption": "long caption", "caption_medium": None if nested else "short caption",
               "metadata_json": json.dumps({"captions": {"caption": {"medium": "nested short"}}}) if nested else None,
               "w": 384, "h": 384,
               "images": [{"shard": "shard-00000.tar", "off": 512, "size": len(payload)}]}
        pq_dir = part / "parquet" if standard else part
        pq_dir.mkdir(exist_ok=True)
        pq.write_table(pa.Table.from_pylist([row]), pq_dir / "shard-00000.parquet")
        if not standard:
            result = prepare_one(pq_dir / "shard-00000.parquet")
            self.assertEqual(result["status"], "written")

    def dataset(self, **kwargs):
        args = dict(self.args, giga_dataset=self.config)
        args.update(kwargs)
        return TarParquetDataset(**args)

    def test_caption_priority_and_no_video_fallback(self):
        self.assertEqual(caption_pair({"caption": "L", "caption_medium": "S",
                                      "metadata_json": "malformed"}), ("L", "S"))
        self.assertEqual(extract_caption_pair({"metadata_json": {"captions": {"caption": {
            "long": "L", "medium": "S"}}}}), ("L", "S"))
        self.assertEqual(caption_pair({"caption": "L", "metadata_json": json.dumps({
            "original": {"caption_medium": "VIDEO"}})}), ("L", None))

    def test_preprocessing_is_incremental_and_training_never_parses_metadata(self):
        p = self.giga / "source/part-00001/shard-00000.parquet"
        before = p.read_bytes()
        self.assertEqual(prepare_one(p)["status"], "current")
        self.assertEqual(p.read_bytes(), before)
        normalized = pq.read_table(p.parent / "parquet_train" / p.name)
        self.assertNotIn("metadata_json", normalized.column_names)
        self.assertEqual(normalized["caption_medium"][0].as_py(), "nested short")
        self.assertIsNone(pq.read_table(p)["caption_medium"][0].as_py())
        self.assertEqual(caption_pair({"caption": "L", "metadata_json": {
            "captions": {"caption": {"medium": "S"}}}}), ("L", None))

    def test_real_adapter_mmap_pair_count_paths_and_decode(self):
        cfg = dict(dataset_type="tar_parquet", database_path=str(self.images),
                   image_sources=["photo"], buckets=["256x256"], giga_dataset=self.config)
        ds = GigaLMDBDataset(cfg, index_cache_dir=str(self.root / "cache"))
        self.assertEqual(len(ds.records), 5)  # one legacy image + two image pairs
        self.assertEqual([ds.records[i]["caption"] for i in range(5)],
                         ["long caption", "long caption", "short caption", "long caption", "nested short"])
        hashes = []
        for start in (1, 3):
            a, b = ds.records[start], ds.records[start + 1]
            self.assertEqual(a["image_path"], b["image_path"])
            self.assertNotEqual(a["sample_id"], b["sample_id"])
            directory, stem, location = a["image_path"][6:].rsplit("/", 2)
            off, size = map(int, location.split(":"))
            with open(Path(directory) / (stem + ".tar"), "rb") as f:
                f.seek(off)
                payload = f.read(size)
            with Image.open(io.BytesIO(payload)) as im:
                im.load()
                self.assertEqual(im.size, (384, 384))
            hashes.append(hashlib.sha256(payload).hexdigest())
        self.assertNotEqual(hashes[0], hashes[1])  # repeated stem, different part
        self.assertEqual(len(ds.bucket_indices["256x256"]), 5)
        for info in ds.read_stats["image"].values():
            self.assertGreaterEqual(info["total"], info["valid"])
        with patch.object(TarParquetDataset, "_read_parquet", side_effect=AssertionError("cache miss")):
            cached = self.dataset()
            with patch("data.datasets.giga_dataset.discover_giga_shards", side_effect=AssertionError("frozen scan")):
                frozen = self.dataset(freeze_index_signature=True)
        self.assertEqual(cached.index_fingerprint, frozen.index_fingerprint)
        self.assertEqual([frozen.records[i] for i in range(5)], [ds.records[i] for i in range(5)])

    def test_legacy_cache_fingerprint_unchanged(self):
        ds = TarParquetDataset(**self.args)
        old = LmdbParquetDataset._index_fingerprint(ds, True, False, None, None, None)
        self.assertEqual(ds.index_fingerprint, old)
        self.assertEqual(len(ds.records), 1)
        self.assertNotEqual(self.dataset().index_fingerprint, old)

    def test_tar_locality_keeps_both_captions_across_ranks(self):
        from data.samplers.bucket_sampler import BucketBatchSampler
        ds = self.dataset()
        # Four giga records divide evenly across two ranks; same offsets must
        # remain separate samples, even after TAR locality sorting.
        seen = []
        for rank in range(2):
            sampler = BucketBatchSampler({"256x256": [1, 2, 3, 4]}, batch_size=1,
                                         rank=rank, world_size=2, sort_keys_fn=ds.records.read_keys)
            sampler.configure_tar_locality({"block_samples": 128})
            seen.extend(index for batch in sampler for index in batch)
        self.assertEqual(sorted(seen), [1, 2, 3, 4])

    def test_new_shard_and_same_count_replacement_invalidate(self):
        a = self.dataset()
        self.make_shard(self.giga / "source" / "part-00002")
        unlisted = self.dataset()
        self.assertEqual(a.index_fingerprint, unlisted.index_fingerprint)
        self.config["sources"].append("source/part-00002")
        b = self.dataset()
        self.assertNotEqual(a.index_fingerprint, b.index_fingerprint)
        self.assertEqual(len(b.records), 7)
        p = self.giga / "source" / "part-00002" / "shard-00000.parquet"
        rows = pq.read_table(p).to_pylist()
        rows[0]["caption_medium"] = "changed short caption"
        pq.write_table(pa.Table.from_pylist(rows), p)
        self.assertFalse(normalized_is_current(p, p.parent / "parquet_train" / p.name))
        with self.assertRaisesRegex(RuntimeError, "预处理"):
            self.dataset()
        prepare_one(p)
        c = self.dataset()
        self.assertNotEqual(b.index_fingerprint, c.index_fingerprint)
        self.assertEqual(c.records[6]["caption"], "changed short caption")

    def test_incomplete_shards_excluded_and_missing_caption_skips_pair(self):
        part = self.giga / "source" / "part-00000"
        (part / "shard-incomplete.parquet").write_bytes(b"incomplete")
        (part / ".relay-temp.tar").write_bytes(b"transfer")
        manifest, _, pending = discover_giga_shards(self.config)
        self.assertEqual(len(manifest), 2)
        self.assertEqual(pending, {"source/part-00000": 1, "source/part-00001": 0})
        p = part / "shard-00000.parquet"
        rows = pq.read_table(p).to_pylist()
        rows[0]["caption_medium"] = None
        pq.write_table(pa.Table.from_pylist(rows), p)
        prepare_one(p)
        rows, _, stats = read_giga_shard(manifest[0])
        self.assertEqual(rows, [])
        self.assertEqual(stats["missing_short"], 1)
        self.assertEqual(stats["filtered_no_caption"], 1)

    def test_offsets_and_config_fail_explicitly(self):
        manifest, _, _ = discover_giga_shards(self.config)
        source, path, _ = manifest[0]
        with self.assertRaisesRegex(ValueError, "偏移"):
            read_giga_shard((source, path, 1))
        with self.assertRaisesRegex(ValueError, "重复"):
            normalize_giga_config(dict(self.config, sources=["source/part-00000", "source/part-00000"]))
        with self.assertRaisesRegex(ValueError, "显式列出"):
            normalize_giga_config(dict(self.config, sources=["source"]))
        with self.assertRaisesRegex(ValueError, "image_training_enabled"):
            self.dataset(image_training_enabled=False)
        with self.assertRaisesRegex(ValueError, "tar_parquet"):
            GigaLMDBDataset(dict(dataset_type="lmdb_parquet", giga_dataset=self.config))


if __name__ == "__main__":
    unittest.main()
