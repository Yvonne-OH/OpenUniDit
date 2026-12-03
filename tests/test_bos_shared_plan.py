from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from optimizations.opportunistic_bos import UniqueBosSampler
from optimizations.shared_bos_plan import SharedBosPlan
import test_bos_optional as fixtures


class PlannerTest(unittest.TestCase):
    def test_two_ranks_share_one_exact_epoch_order_with_tied_caption_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, logger = Path(tmp), Mock()
            n = 1532
            columns = [np.arange(n, dtype=np.int32)[::-1], np.zeros(n, np.uint16),
                       np.arange(n, dtype=np.uint32)//83, np.arange(n, dtype=np.int64)//2]
            paths = []
            for i, column in enumerate(columns):
                path = root / f"column-{i}.npy"
                np.save(path, column)
                paths.append(str(path))

            def read_columns(indices):
                rows = columns[0][indices]
                return tuple(column[rows] for column in columns[1:])

            sampler_args = dict(batch_size=4, world_size=2, seed=11, weights={"unused": 0},
                                bucket_batch_sizes={"second": 3})
            pools = {"first": np.arange(1000, dtype=np.int32),
                     "second": np.arange(1000, 1500, dtype=np.int32),
                     "unused": np.arange(1500, n, dtype=np.int32)}
            samplers = [UniqueBosSampler(pools, rank=rank, **sampler_args) for rank in range(2)]
            for sampler in samplers:
                sampler.configure_tar_locality({"block_samples": 13}, read_columns)
            for epoch in (0, 1):
                for rank, sampler in enumerate(samplers):
                    sampler.node_plan = None
                    sampler.set_start_batch(17+rank, epoch)
                expected = [list(sampler) for sampler in samplers]
                plans = [SharedBosPlan(s, root, "test-plan", epoch, paths, logger) for s in samplers]
                stop = threading.Event()
                with ThreadPoolExecutor(2) as pool:
                    futures = [pool.submit(plan.prepare, stop) for plan in plans]
                    for future in futures:
                        future.result(timeout=10)
                self.assertEqual(plans[0].target, plans[1].target)
                self.assertEqual([list(sampler) for sampler in samplers], expected)
                for sampler in samplers:
                    self.assertIsInstance(sampler.node_plan[1], np.memmap)
                    self.assertEqual(sampler.node_plan[0]["first"].dtype, np.int32)
                    self.assertFalse(sampler.node_plan[1].flags.writeable)
            starts = [call for call in logger.info.call_args_list if "BOS_PLAN_START" in call.args[0]]
            self.assertEqual(len(starts), 2, "one planner process for each epoch")


    def test_reuses_immutable_plan_after_changing_download_pool_size(self):
        from data.sdk.node_download import job_cache_root
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            old = job_cache_root(base, 2**30, 2)
            new = job_cache_root(base, 2**30, 32)
            self.assertNotEqual(old, new)
            sampler = UniqueBosSampler({"a": np.arange(32, dtype=np.int32)}, batch_size=2)
            logger = Mock()
            original = SharedBosPlan(sampler, old, "same-data", 0, [], logger)
            original.prepare(threading.Event())
            expected = list(sampler)
            restarted = SharedBosPlan(sampler, new, "same-data", 0, [], logger)
            with patch.object(restarted, "_build", side_effect=AssertionError("must reuse cached order")):
                restarted.prepare(threading.Event())
            self.assertEqual(restarted.state, "ready")
            self.assertEqual(list(sampler), expected)


class PfsDuringPlanning(fixtures.Tests):
    def test_slow_planner_does_not_block_pfs(self):
        data = fixtures.MixedDataset(self.cfg, self.spec, pfs=24, bos=8)
        data.index_fingerprint = "plan-test"
        entered = threading.Event()

        def wait_until_close(plan, stop):
            entered.set()
            stop.wait(5)

        with patch.object(SharedBosPlan, "prepare", wait_until_close):
            stream = self.stream(data)
            self.assertTrue(entered.wait(2))
            self.assertTrue(stream.wait_ready(2, 2)["ready"])
            values = [i for batch in self.drain(stream) for i in batch["values"]]
            self.assertEqual(sorted(values), list(range(24)))
            self.assertEqual(stream.summary()["unconsumed_bos_batches"], 4)
