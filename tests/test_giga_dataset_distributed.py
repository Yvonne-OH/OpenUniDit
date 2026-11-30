"""CPU/Gloo two-rank integration of the real index-cache synchronization path."""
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
    dist.init_process_group("gloo", init_method="file://" + root + "/rendezvous",
                            rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        guard = (patch("data.datasets.giga_dataset.discover_giga_shards",
                       side_effect=AssertionError("nonzero rank must not scan")) if rank else nullcontext())
        with guard:
            first = TarParquetDataset(**args, giga_dataset=config)
            assert len(first.records) == 5
            hashes = [None, None]
            dist.all_gather_object(hashes, first.index_fingerprint)
            assert hashes[0] == hashes[1]
            if rank == 0:
                p = Path(config["database_path"]) / "source/part-00001/shard-00000.parquet"
                rows = pq.read_table(p).to_pylist()
                rows[0]["caption_medium"] = "second construction"
                pq.write_table(pa.Table.from_pylist(rows), p)
                from data.datasets.giga_preprocess import prepare_one
                prepare_one(p)
            dist.barrier()
            second = TarParquetDataset(**args, giga_dataset=config)
            dist.all_gather_object(hashes, second.index_fingerprint)
            assert hashes[0] == hashes[1] and second.index_fingerprint != first.index_fingerprint
            assert second.records[4]["caption"] == "second construction"
    finally:
        dist.destroy_process_group()


class GigaDistributedTest(unittest.TestCase):
    def test_two_ranks_share_snapshot_and_new_instance_does_not_reuse_stale_store(self):
        import torch.multiprocessing as mp
        from test_giga_dataset import GigaDatasetTest
        fixture = GigaDatasetTest()
        fixture.setUp()
        try:
            mp.spawn(worker, args=(str(fixture.root), fixture.args, fixture.config),
                     nprocs=2, join=True)
        finally:
            fixture.tearDown()
