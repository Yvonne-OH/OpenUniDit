"""torchrun --standalone --nproc-per-node=2 tests/test_checkpoint_storage.py

Optional CHECKPOINT_TEST_PRIMARY and CHECKPOINT_TEST_BACKUP point to writable
parents. Only unique, temporary subdirectories are used.
"""
from datetime import timedelta
import errno
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from test_zero2_ema import Zero2EMA, new_engine, step


def check(primary, backup):
    # Reuse the CPU suite's production function extraction to avoid importing
    # GPU-only attention kernels. ZeRO, AdamW and EMA are real on both ranks.
    from test_deepspeed_state_fallback import helpers
    ns = helpers()
    ns["_dist_rank"] = dist.get_rank
    train = SimpleNamespace(**ns)

    cfg = {"checkpoint_fallback_root": str(backup.parent)}
    ema_cfg = {"enabled": True, "decay": 0.9}
    rank = dist.get_rank()
    engine = new_engine()
    avg = Zero2EMA.create(engine, ema_cfg, 0)
    writer = engine.checkpoint_engine
    original = writer.save
    state = primary / "checkpoints/state"

    def save(i, **options):
        def cursor(root, run):
            engine.giga_data_cursor = {"completed": i, "root": str(root)}

        return train.save_training_snapshot(engine, state, primary, i, 8 * i, avg,
                                            training=dict(cfg, **options), prepare_cursor=cursor)

    def injected(state_dict, path):
        if rank == 1 and Path(path).is_relative_to(primary):
            raise OSError(errno.ENOSPC, "injected disk full")
        return original(state_dict, path)

    step(engine, 1)
    avg.update(engine)
    assert save(1) == primary
    step(engine, 2)
    avg.update(engine)
    with patch.object(writer, "save", injected):
        assert save(2) == backup
        assert writer.save is injected
    dist.barrier()
    assert writer.save == original
    assert (state / "latest").read_text() == "step-1"
    assert not (state / "step-2").exists()
    assert not list((primary / "checkpoints").glob(".pending-*"))
    for folder in ("ema", "weights"):
        assert (backup / "checkpoints" / folder / "step-00000002.safetensors").is_file()

    def build():
        return new_engine(), None, None, {}

    bundle, i, restored = train._resume_deepspeed(build, primary, ema_cfg, logging.getLogger(), backup)
    resumed = bundle[0]
    assert i == 2 and restored.updates == 2 and resumed.giga_samples_seen == 16
    assert resumed.giga_data_cursor == {"completed": 2, "root": str(backup)}
    for model, ema in ((engine, avg), (resumed, restored)):
        step(model, 3)
        ema.update(model)
    for a, b in zip(engine.module.parameters(), resumed.module.parameters(), strict=True):
        assert torch.equal(a, b)
    for a, b in zip(avg.shadow, restored.shadow, strict=True):
        assert torch.equal(a, b)
    assert save(3, checkpoint_min_free_gib=10**12) == backup
    assert train.load_pure_weights(resumed, primary, strict_resume=True, backup_dir=backup) == 3
    assert resumed.giga_resume_from_output
    step(engine, 4)
    avg.update(engine)
    with patch.object(writer, "save", side_effect=ValueError("injected bad state")):
        try:
            save(4)
        except RuntimeError as exc:
            assert "bad state" in str(exc)
        else:
            raise AssertionError("non-storage failure ignored")
    with patch.object(writer, "save", side_effect=OSError(errno.EDQUOT, "quota")):
        try:
            save(4)
        except RuntimeError as exc:
            assert "both" in str(exc)
        else:
            raise AssertionError("dual failure ignored")
    assert (backup / "checkpoints/state/latest").read_text() == "step-3"
    assert save(4) == primary
    _, i, _ = train._resume_deepspeed(build, primary, ema_cfg, logging.getLogger(), backup)
    assert i == 4
    for i, suffix, failing_rank in ((5, "latest.pt", 0), (6, "ema-rank-00001.safetensors", 1)):
        step(engine, i)
        avg.update(engine)

        def fail_export(path, write):
            if rank == failing_rank and path.name == suffix and path.is_relative_to(primary):
                raise OSError(errno.EDQUOT, "injected export error")
            return train.atomic_write(path, write)

        with patch.dict(ns, atomic_write=fail_export):
            assert save(i) == backup
        assert (state / "latest").read_text() == "step-4"
        assert not (state / f"step-{i}").exists()


if __name__ == "__main__":
    import deepspeed
    deepspeed.ops.__compatible_ops__["deepspeed_shm_comm"] = False
    deepspeed.init_distributed(dist_backend="gloo", timeout=timedelta(seconds=90))
    assert dist.get_world_size() == 2
    with TemporaryDirectory(dir=os.getenv("CHECKPOINT_TEST_PRIMARY")) as p, \
            TemporaryDirectory(dir=os.getenv("CHECKPOINT_TEST_BACKUP")) as b:
        paths = [p, b]
        dist.broadcast_object_list(paths, src=0)
        check(*(Path(root) / "experiment" for root in paths))
        dist.barrier()
    if dist.get_rank() == 0:
        print("PASS checkpoint fallback: single shard, EMA, resume, free space, dual failure, primary recovery")
    dist.destroy_process_group()
