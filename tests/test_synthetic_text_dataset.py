"""Exercise multi-caption expansion through the real mmap dataset adapter."""
import io
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

import test_giga_dataset
from data.datasets.synthetic_text_dataset import (
    normalize_synthetic_text_config, caption_variants,
    discover_synthetic_text_shards, read_synthetic_text_shard,
)
from data.datasets.tar_database import TarParquetDataset
from data.lmdb_dataset import GigaLMDBDataset


class SyntheticTextTest(unittest.TestCase):
    def setUp(self):
        self.fixture = test_giga_dataset.GigaDatasetTest()
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        self.root = self.fixture.root
        self.directory = self.fixture.images / "text"
        self.fixture.make_shard(self.directory, standard=True)
        self.path = self.directory / "parquet/shard-00000.parquet"
        row = pq.read_table(self.path).to_pylist()[0]
        row.update(caption="English", caption_zh="中文", caption_native="日本語")
        self.row = row
        self.write([row])
        self.config = normalize_synthetic_text_config(dict(
            database_path=str(self.fixture.images), sources=["text"]))

    def write(self, rows):
        pq.write_table(pa.Table.from_pylist(rows), self.path)

    def dataset(self, **extra):
        cfg = dict(dataset_type="tar_parquet", database_path=str(self.fixture.images),
                   image_sources=["photo"], buckets=["256x256"],
                   giga_dataset=self.fixture.config, synthetic_text_dataset=self.config)
        cfg.update(extra)
        return GigaLMDBDataset(cfg, index_cache_dir=str(self.root / "cache"))

    def test_mmap_expansion_decode_bucket_count_and_cache(self):
        ds = self.dataset()
        self.assertEqual(len(ds.records), 8)  # photo + 4 giga captions + 3 text captions
        records = [ds.records[i] for i in range(5, 8)]
        self.assertEqual([r["caption"] for r in records], ["English", "中文", "日本語"])
        self.assertEqual(len({r["sample_id"] for r in records}), 3)
        self.assertEqual(len({r["image_path"] for r in records}), 1)
        self.assertEqual(len(ds.bucket_indices["256x256"]), 8)
        off, size = map(int, records[0]["image_path"].rsplit("/", 1)[1].split(":"))
        with (self.directory / "shard-00000.tar").open("rb") as f:
            f.seek(off)
            with Image.open(io.BytesIO(f.read(size))) as im:
                im.load()
                self.assertEqual(im.size, (384, 384))
        with patch.object(TarParquetDataset, "_read_parquet", side_effect=AssertionError("cache miss")):
            cached = self.dataset()
            with patch("data.datasets.synthetic_text_dataset.discover_synthetic_text_shards",
                       side_effect=AssertionError("frozen scan")):
                frozen = self.dataset(freeze_index_signature=True)
        self.assertEqual(ds.index_fingerprint, cached.index_fingerprint)
        self.assertEqual(ds.index_fingerprint, frozen.index_fingerprint)

    def test_dedup_empty_and_stable_ids(self):
        self.write([dict(self.row, caption_native="中文"),
                    dict(self.row, caption="", caption_zh="[]", caption_native="日本語")])
        manifest, _, _ = discover_synthetic_text_shards(self.config)
        rows, _, stats = read_synthetic_text_shard(manifest[0])
        self.assertEqual([r["caption"] for r in rows], ["English", "中文", "日本語"])
        self.assertEqual([r["sample_id"] for r in rows], [0, 1, 5])
        self.assertEqual(stats["duplicates_removed"], 1)
        self.assertEqual(len(caption_variants(dict(self.row, caption_native="中文"),
                                             dict(self.config, deduplicate_captions=False))), 3)

    def test_incomplete_and_out_of_bounds(self):
        (self.directory / "shard-pending.tar").write_bytes(b"pending")
        manifest, _, pending = discover_synthetic_text_shards(self.config)
        self.assertEqual(len(manifest), 1)
        self.assertEqual(pending["text"], 1)
        self.write([dict(self.row, images=[dict(self.row["images"][0], size=10**12)])])
        with self.assertRaisesRegex(ValueError, "偏移越界"):
            read_synthetic_text_shard(manifest[0])

    def test_same_count_replacement_and_caption_config_invalidate_cache(self):
        first = self.dataset()
        self.write([dict(self.row, caption_native="modified native description")])
        second = self.dataset()
        self.assertNotEqual(first.index_fingerprint, second.index_fingerprint)
        third = self.dataset(synthetic_text_dataset=dict(self.config, caption_fields=["caption"]))
        self.assertNotEqual(second.index_fingerprint, third.index_fingerprint)
        self.assertEqual(len(third.records), 6)

    def test_reject_double_counting_and_invalid_config(self):
        with self.assertRaisesRegex(ValueError, "同时"):
            self.dataset(image_sources=["photo", "text"])
        with self.assertRaisesRegex(ValueError, "显式"):
            self.dataset(image_sources=[])
        with self.assertRaisesRegex(ValueError, "tar_parquet"):
            self.dataset(dataset_type="lmdb_parquet")
        for update in [dict(sources=["../text"]), dict(caption_fields=["local_caption"]),
                       dict(deduplicate_captions="true")]:
            with self.assertRaises(ValueError):
                normalize_synthetic_text_config(dict(self.config, **update))


if __name__ == "__main__":
    unittest.main()
