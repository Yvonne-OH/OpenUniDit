"""Rank-zero snapshot publication and cache refresh for multi-caption records."""
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
import unittest
from unittest.mock import patch


def worker(rank, root, args, config):
    import torch.distributed as dist
    import pyarrow as pa
    import pyarrow.parquet as pq
    from data.datasets.tar_database import TarParquetDataset
    dist.init_process_group("gloo", init_method="file://" + root + "/text-rendezvous",
                            rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        guard = (patch("data.datasets.synthetic_text_dataset.discover_synthetic_text_shards",
                       side_effect=AssertionError("nonzero rank must not scan")) if rank else nullcontext())
        with guard:
            first = TarParquetDataset(**args, synthetic_text_dataset=config)
            assert len(first.records) == 4
            hashes = [None, None]
            dist.all_gather_object(hashes, first.index_fingerprint)
            assert hashes[0] == hashes[1]
            if rank == 0:
                p = Path(config["database_path"]) / "text/parquet/shard-00000.parquet"
                rows = pq.read_table(p).to_pylist()
                rows[0]["caption_native"] = "new native description"
                pq.write_table(pa.Table.from_pylist(rows), p)
            dist.barrier()
            second = TarParquetDataset(**args, synthetic_text_dataset=config)
            dist.all_gather_object(hashes, second.index_fingerprint)
            assert hashes[0] == hashes[1] and second.index_fingerprint != first.index_fingerprint
            assert second.records[3]["caption"] == "new native description"
    finally:
        dist.destroy_process_group()


class SyntheticTextDistributedTest(unittest.TestCase):
    def test_two_ranks_share_snapshot_and_refresh(self):
        import torch.multiprocessing as mp
        from test_synthetic_text_dataset import SyntheticTextTest
        fixture = SyntheticTextTest()
        fixture.setUp()
        try:
            mp.spawn(worker, args=(str(fixture.root), fixture.fixture.args, fixture.config),
                     nprocs=2, join=True)
        finally:
            fixture.doCleanups()
