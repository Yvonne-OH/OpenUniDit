import ast
import hashlib
import json
import logging
import queue
from pathlib import Path
from types import SimpleNamespace

import pytest
from optimizations.opportunistic_bos import OptionalBosStream, _lane_state

trainer = Path(__file__).resolve().parents[1] / "scripts/train/train_giga_exp.py"
tree = ast.parse(trainer.read_text())
scope = dict(hashlib=hashlib, json=json, _dist_rank=lambda: 0,
             dist=SimpleNamespace(get_world_size=lambda: 256), checkpoint_distributed=lambda: True)
functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in ("restore_data_cursor", "sampler_signature")]
exec(compile(ast.Module(body=functions, type_ignores=[]), str(trainer), "exec"), scope)


class Plan:
    pfs = range(38867)
    bos = range(513931)
    optional_bos_policy = dict(mode="pfs_backed")
    bos_index_fingerprint = "new"
    world_size = 256
    max_epochs = 1

    def __len__(self):
        return len(self.pfs) + len(self.bos)


def check_resize(cursor, expected=None):
    engine = SimpleNamespace(giga_data_cursor=cursor, giga_ready_pipeline_enabled=True)
    args = engine, Plan(), 38000, 3, logging.getLogger("resize")
    with pytest.raises(ValueError):
        scope["restore_data_cursor"](*args)
    epoch, offset = scope["restore_data_cursor"](*args, "step")
    state = engine.giga_ready_resume_state
    p, left = _lane_state(state, 0, 38867, 1, "p")
    b, remote = _lane_state(state, 38867, 513931, 1, "b")
    assert epoch == 0 and offset == p["batch_offset"] < 38867
    assert offset + b["batch_offset"] == 114000
    assert left + remote == 438798
    if expected:
        assert (offset, left, remote) == expected, (offset, left, remote)
    return offset, left, remote


def test_resize():
    policy = dict(mode="pfs_backed", pfs_batches=41000, bos_batches=550000)
    ranks = [dict(epoch=0, epoch_length=591000, batch_offset=n,
                  consumed_ranges=[[41000, 41000 + 114000 - n]],
                  optional_bos=dict(policy=policy)) for n in [17000, 17890] * 120]
    check_resize(dict(version=2, stream_kind="ready_first_distributed", world_size=240,
                      rank_cursors=ranks), (17445, 21422, 417376))
    check_resize(None)


def test_bos_only_warmup():
    stream = OptionalBosStream.__new__(OptionalBosStream)
    stream._pfs_stream = stream._bos_pending = None
    stream._bos_remaining = 10
    stream._bos_queue = queue.Queue()
    assert not stream.wait_ready(1, 0)["ready"]
    batch = object()
    stream._bos_queue.put(batch)
    assert stream.wait_ready(1, 0)["ready"]
    assert stream._bos_pending is batch and stream._bos_remaining == 10


def test_no_progress_stops_before_save():
    guard, = [n for n in ast.walk(tree) if isinstance(n, ast.If)
              and isinstance(n.test, ast.Name) and n.test.id == "no_updates"]
    stream = SimpleNamespace(optional_bos=True, close=lambda: None)
    env = dict(data_stream=stream, step=38000, max_steps=184266,
               logger=logging.getLogger("resize"), no_updates=True)
    with pytest.raises(RuntimeError, match="No complete training window"):
        exec(compile(ast.Module(body=[guard], type_ignores=[]), str(trainer), "exec"), env)
