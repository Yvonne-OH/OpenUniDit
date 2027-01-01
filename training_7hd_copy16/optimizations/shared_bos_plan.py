"""Elect a CPU planner per node and open the resulting immutable mmap arrays."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from data.sdk.async_cache import PrefetchFailure


class SharedBosPlan:
    def __init__(self, sampler, root, signature, epoch, index_columns, logger):
        self.sampler, self.logger, self.epoch = sampler, logger, epoch
        self.root = root
        self.keys = list(sampler.bucket_indices)
        self.count = len(sampler)
        self.meta = dict(keys=self.keys, count=self.count, epoch=epoch, columns=index_columns,
                         sizes={key: sampler._batch_size_for_bucket(key) for key in self.keys},
                         world_size=sampler.world_size, seed=sampler.seed_for_epoch(epoch),
                         locality=sampler.tar_locality_order)
        identity = [1, signature, self.keys, [len(v) for v in sampler.bucket_indices.values()],
                    self.meta["seed"], self.meta["sizes"], self.meta["world_size"], self.meta["locality"], index_columns]
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
        self.target = root / f"plan-{key}"
        self.stage = root / f".plan-{key}.building"
        self.lock_path = root / f"plan-{key}.lock"
        self.error_path = root / f"plan-{key}.error"
        self.state = "waiting"

    def _published_plan(self):
        if self.target.is_dir():
            return self.target
        if self.root.name.startswith("node-download-"):
            # The download pool size is part of its cache namespace, but does
            # not change the immutable, dataset-keyed epoch order.
            for root in self.root.parent.glob("node-download-*"):
                candidate = root / self.target.name
                if candidate.is_dir():
                    return candidate
        return None

    def _open(self, target):
        pools = {key: np.load(target / f"bucket-{i}.npy", mmap_mode="r", allow_pickle=False)
                 for i, key in enumerate(self.keys)}
        order = np.load(target / "order.npy", mmap_mode="r", allow_pickle=False)
        for key, pool in pools.items():
            if pool.dtype.kind not in "iu" or pool.shape != (len(self.sampler.bucket_indices[key]),):
                raise PrefetchFailure("Invalid BOS cached epoch pool")
        if order.dtype.kind not in "iu" or order.shape != (self.count,):
            raise PrefetchFailure("Invalid BOS cached epoch order")
        return pools, order

    def _build(self, lock, stop):
        # Input and output overlap only during publication. Peak temporary
        # space is bounded by twice the compact row IDs plus the batch order.
        input_bytes = sum(a.nbytes for a in self.sampler.bucket_indices.values())
        if self.stage.exists():
            shutil.rmtree(self.stage)
        if shutil.disk_usage(self.root).free < 2*input_bytes + 8*self.count + 64*2**20:
            raise PrefetchFailure("Insufficient node-local disk for BOS epoch plan")
        self.stage.mkdir(mode=0o700)
        proc = None
        try:
            for i, pool in enumerate(self.sampler.bucket_indices.values()):
                if stop.is_set():
                    return
                np.save(self.stage / f"input-{i}.npy", pool, allow_pickle=False)
            (self.stage / "input.json").write_text(json.dumps(self.meta))
            if stop.is_set():
                return
            repo = str(Path(__file__).resolve().parents[1])
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([repo, *map(str, sys.path)]))
            cmd = [sys.executable, "-m", "data.samplers.bos_epoch_plan",
                   str(self.stage), str(self.target), str(os.getpid())]
            self.state = "building"
            self.logger.info("BOS_PLAN_START epoch=%d samples=%d batches=%d",
                             self.epoch, sum(len(v) for v in self.sampler.bucket_indices.values()), self.count)
            proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, pass_fds=(lock,))
            while proc.poll() is None:
                if stop.wait(.25):
                    return
            if proc.returncode != 0 or not self.target.is_dir():
                raise PrefetchFailure("BOS epoch planner exited before publication")
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            shutil.rmtree(self.stage)

    def prepare(self, stop):
        start = time.monotonic()
        try:
            with self.lock_path.open("a") as lock_file:
                while not stop.is_set():
                    published = self._published_plan()
                    if published is not None:
                        self.sampler.node_plan = self._open(published)
                        self.state = "ready"
                        self.logger.info("BOS_PLAN_READY epoch=%d mode=node_mmap seconds=%.2f",
                                         self.epoch, time.monotonic()-start)
                        return
                    try:
                        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        stop.wait(.25)
                        continue
                    try:
                        if self._published_plan() is None:
                            # Do not have all ranks retry the same fatal build
                            # immediately. A later launch can retry after cooldown.
                            if self.error_path.exists() and time.time()-self.error_path.stat().st_mtime < 60:
                                raise PrefetchFailure("Node BOS epoch plan recently failed")
                            try:
                                self._build(lock_file.fileno(), stop)
                            except Exception:
                                self.error_path.touch()
                                raise
                    finally:
                        fcntl.flock(lock_file, fcntl.LOCK_UN)
        except Exception:
            self.state = "failed"
            raise
