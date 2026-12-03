"""Build the rank-independent, checkpoint-compatible BOS epoch order.

This module runs in a CPU subprocess and imports no training or Torch code.
"""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import sys

import numpy as np

from .tar_locality import reorder_for_tar_locality


def build_arrays(pools, sizes, count, world_size, seed, locality,
                 read_keys=None, read_columns=None, progress=None):
    rng = random.Random(seed)
    # Locality has a separate RNG. Processing one bucket at a time preserves
    # the old permutation, including the relative order of tied caption keys.
    for pos, (key, items) in enumerate(pools.items()):
        if progress is not None:
            progress(pos, key, len(items))
        pool = np.array(items, copy=True)
        rng.shuffle(pool)
        if locality is not None:
            seed_text = f"tar-locality-v1\0{seed}\0{key}".encode()
            block_seed = int.from_bytes(hashlib.sha256(seed_text).digest()[:8], "little")
            pool = reorder_for_tar_locality(
                pool, read_keys, rank_batch_size=sizes[key], world_size=world_size,
                block_samples=locality["block_samples"], seed=block_seed,
                read_columns_fn=read_columns, as_array=True,
            )
        yield f"bucket-{pos}.npy", pool
        del pool
    order = np.arange(count, dtype=np.int32 if count <= 2**31 else np.int64)
    rng.shuffle(order)
    yield "order.npy", order


def _run(stage, target, parent_pid):
    # Kill a large shuffle if its training process disappears unexpectedly.
    if sys.platform == "linux":
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
            raise OSError(ctypes.get_errno(), "Cannot watch planner parent")
    if os.getppid() != parent_pid:
        return
    meta = json.loads((stage / "input.json").read_text())
    pools = {key: np.load(stage / f"input-{i}.npy", mmap_mode="r", allow_pickle=False)
             for i, key in enumerate(meta["keys"])}
    columns = [np.load(path, mmap_mode="r", allow_pickle=False) for path in meta["columns"]]

    def read_columns(indices):
        kept, src, stem, offset = columns
        rows = kept[indices]
        return src[rows], stem[rows], offset[rows]

    def progress(i, key, count):
        print(f"BOS_PLAN_BUCKET epoch={meta['epoch']} bucket={key} "
              f"bucket_index={i+1}/{len(pools)} samples={count}", flush=True)

    output = stage / "output"
    output.mkdir()
    for filename, arr in build_arrays(
        pools, meta["sizes"], meta["count"], meta["world_size"], meta["seed"],
        meta["locality"], read_columns=read_columns if columns else None, progress=progress,
    ):
        np.save(output / filename, arr, allow_pickle=False)
    os.rename(output, target)


if __name__ == "__main__":
    try:
        _run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
    except Exception as exc:
        print(f"BOS_PLAN_WORKER_FAILED error={type(exc).__name__}", flush=True)
        raise SystemExit(1) from None
