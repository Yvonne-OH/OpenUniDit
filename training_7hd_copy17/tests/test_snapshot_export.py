"""Run with python -B tests/test_snapshot_export.py. CPU-only local Gloo, synthetic DS writer."""
import ast
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys
import subprocess
import tempfile
import time
from types import SimpleNamespace
import uuid
import runpy

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
import torch.distributed as dist
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from optimizations.snapshot_export import ExportQueue, pending
from optimizations.tar_usage import TarUsageTracker
from optimizations.zero2_ema import Zero2EMA

# Exercise the entrypoint without importing the dataset, trackers or GPU kernels.
def load_helpers(root):
    path = root / "scripts/train/train_giga_exp.py"
    tree = ast.parse(path.read_text())
    helpers = {"_dist_rank", "_semantic_metadata", "atomic_write", "save_torch_weights",
               "save_pure_weights", "save_training_snapshot", "prune_state_checkpoints",
               "latest_state_tag", "_state_plan", "_ckpt_dir_size_gib", "load_training_checkpoint",
               "_warn_semantic_mismatch", "_read_checkpoint_metadata", "load_weight_candidates",
               "checkpoint_distributed"}
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in helpers]
    namespace = globals().copy()
    exec(compile(tree, str(path), "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in helpers})


train = load_helpers(ROOT)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        shared = torch.arange(16, dtype=torch.bfloat16)
        self.a = torch.nn.Parameter(shared[6:9])
        self.b = torch.nn.Parameter(shared[:6].view(2, 3))
        self.c = torch.nn.Parameter(shared[10:14])
        self.fixed = torch.nn.Parameter(torch.tensor([1.25]), requires_grad=False)
        self.register_buffer("counter", torch.tensor(41))

    def semantic_metadata(self):
        return {"arch": "unit", "flags": [True, False]}


class Writer:
    def is_decoupled(self):
        return False

    def makedirs(self, path):
        path.mkdir(parents=True, exist_ok=True)

    def save(self, state_dict, path):
        torch.save(state_dict, path)


class Engine:
    device = torch.device("cpu")
    lr_scheduler = True
    global_steps = 8
    giga_samples_seen = 8192

    def __init__(self):
        self.module = m = Model()
        rank = dist.get_rank()
        self.optimizer = SimpleNamespace(round_robin_bit16_groups=[[m.b, m.a], [m.c]],
            real_dp_process_group=[None, None],
            single_partition_of_fp32_groups=[torch.arange(n).float() + 10.125 * rank + 1 for n in (5, 3)])
        self.checkpoint_engine = Writer()
        self.skip = False

    def zero_nvme_offload_optimizer(self):
        return False

    def _copy_recovery_script(self):
        pass

    def save_checkpoint(self, directory, tag, client_state, save_latest):
        path = Path(directory) / tag
        self.checkpoint_engine.makedirs(path)
        rank = dist.get_rank()
        if not rank:
            self.checkpoint_engine.save(state_dict=dict(module=self.module.state_dict(), global_steps=8,
                dp_world_size=2, lr_scheduler={"epoch": 8}, **client_state), path=path / "mp_rank_00_model_states.pt")
        if not (rank and self.skip):
            self.checkpoint_engine.save(dict(optimizer_state_dict=dict(base_optimizer_state={"step": 8},
                single_partition_of_fp32_groups=self.optimizer.single_partition_of_fp32_groups)),
                path / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt")
        dist.barrier()

    def load_checkpoint(self, directory, tag, load_optimizer_states, load_lr_scheduler_states):
        assert load_optimizer_states and load_lr_scheduler_states
        path = Path(directory) / tag
        ds = torch.load(path / "mp_rank_00_model_states.pt", weights_only=True)
        self.module.load_state_dict(ds["module"])
        assert ds["lr_scheduler"] == {"epoch": 8}
        optim = torch.load(path / f"bf16_zero_pp_rank_{dist.get_rank()}_mp_rank_00_optim_states.pt",
                           weights_only=True)["optimizer_state_dict"]
        assert optim["base_optimizer_state"]["step"] == 8
        self.optimizer.single_partition_of_fp32_groups = optim["single_partition_of_fp32_groups"]
        return str(path), ds


def compare(base, old):
    for kind in ("weights", "ema"):
        name = f"{kind}/step-00000008.safetensors"
        with safe_open(base / name, framework="pt") as a, safe_open(old / name, framework="pt") as b:
            assert a.metadata() == b.metadata() and a.keys() == b.keys()
            for key in a.keys():
                x, y = a.get_tensor(key), b.get_tensor(key)
                assert x.dtype == y.dtype and torch.equal(x, y)
            print(kind, "exact tensors and metadata", len(a.keys()))
    for folder in (base, old):
        info = json.loads((folder / "weights/latest.json").read_text())
        stat = (folder / "weights/latest.pt").stat()
        assert info.pop("weights_stamp") == [stat.st_size, stat.st_mtime_ns]
        values = torch.load(folder / "weights/latest.pt", weights_only=True)
        if folder == base:
            meta, tensors = info, values
        else:
            assert info == meta and all(torch.equal(v, tensors[k]) for k, v in values.items())


def worker(rank, tmp):
    dist.init_process_group("gloo", init_method=(tmp / "rendezvous").as_uri(), rank=rank, world_size=2)
    primary, backup, old = tmp / "pfs/run", tmp / "nfs/run", tmp / "sync"
    engine = Engine()
    queue = engine._snapshot_exports = ExportQueue(primary, backup)
    ema = Zero2EMA(engine, 0.9)
    ema.updates = 8
    cfg = {"checkpoint_fallback_root": str(backup.parent), "async_snapshot_export": True}

    def cursor(root, run):
        ref = run(lambda: TarUsageTracker().save(root / "tar_usage", 8, rank))
        local = dict(stream_kind="ready_first", version=2, sampler_signature="abc", epoch_length=20,
                     epoch=0, batch_offset=rank, consumed_ranges=[[4, 6]], future_epochs=[],
                     tar_locality_order={"block_samples": 128}, tar_usage_reference=ref)
        ranks = [None, None]
        dist.all_gather_object(ranks, local)
        engine.giga_data_cursor = dict(stream_kind="ready_first_distributed", version=2,
                                       world_size=2, rank_cursors=ranks)

    def save():
        return train.save_training_snapshot(engine, None, primary, 8, 8192, ema, training=cfg, prepare_cursor=cursor)

    engine.skip = True
    try:
        save()
        raise AssertionError("missing optimizer accepted")
    except RuntimeError as exc:
        assert "both" in str(exc)
    assert all(not (r / "checkpoints/state/latest").exists() for r in (primary, backup))
    engine.skip = False
    cfg["checkpoint_min_free_gib"] = 1e20
    start = time.monotonic()
    assert save() == backup
    elapsed = time.monotonic() - start
    assert save() == backup
    base = backup / "checkpoints"
    state = base / "state"
    snap = state / "step-8"
    assert train._state_plan(state, True, 2)[0] == "step-8"
    if not rank:
        assert queue.child.poll() is None and pending(snap)
        (state / "step-9").mkdir()
        (state / "step-9/.previous-latest").write_text("step-8")
        assert train._state_plan(state, True, 2)[0] == "step-8"
        (state / "step-9/.previous-latest").unlink()
        train.prune_state_checkpoints(state, 1)
        assert snap.exists()
        (state / "step-9").rmdir()
    saved = json.loads((snap / "export-v1.json").read_text())
    # Use identical generation, cursor and semantic metadata in the original synchronous path.
    reference = load_helpers(Path(os.environ["BASELINE"])) if "BASELINE" in os.environ else train
    reference.save_pure_weights(engine, old, 8)
    (old / "state").mkdir(parents=True, exist_ok=True)
    if "BASELINE" in os.environ:
        original = runpy.run_path(str(Path(os.environ["BASELINE"]) / "optimizations/zero2_ema.py"))["Zero2EMA"]
        baseline = original(engine, ema.decay)
        baseline.updates = ema.updates
    else:
        baseline = ema
    baseline.save(old / "state", old / "checkpoints/ema/step-00000008.safetensors",
             saved["spec"], engine.module, engine.module.semantic_metadata(), reference.atomic_write)
    for tensor in [*engine.module.state_dict().values(), *ema.shadow]:
        tensor.zero_()
    _, client = train.load_training_checkpoint(engine, state, "step-8")
    ema._restore(snap, 8, client["zero2_ema"])
    assert ema.updates == 8 and engine.module.counter.item() == 41
    assert all(torch.equal(a, b) for a, b in zip(ema.shadow, engine.optimizer.single_partition_of_fp32_groups))
    assert engine.giga_data_cursor["rank_cursors"][rank]["batch_offset"] == rank
    if not rank:
        queue.drain()
        print("save_return_s", elapsed, "total_s", time.monotonic() - start)
        compare(base, old / "checkpoints")
        assert not pending(snap)
    dist.barrier()
    assert reference._state_plan(state, True, 2)[0] == "step-8"
    _, legacy_client = reference.load_training_checkpoint(engine, state, "step-8")
    baseline._restore(snap, 8, legacy_client["zero2_ema"])
    assert baseline.updates == 8
    for kind in ("weights", "ema"):
        target, values, meta = reference.load_weight_candidates(engine, base / kind)
        assert target.is_symlink() and set(values) == set(engine.module.state_dict())
        assert int(meta["step"]) == 8
    _, _, meta = reference.load_weight_candidates(engine, explicit_file=base / "weights/latest.pt")
    assert int(meta["step"]) == 8
    dist.barrier()
    if not rank:
        print("PASS legacy load of state, EMA partitions, both symlinks and latest.pt")
        try:
            from optimizations.checkpoint_storage import _publish
            _publish(tmp, backup, "step-8")
            raise AssertionError("duplicate generation accepted")
        except ValueError:
            pass
        # Crash before completion and corrupted partition. The pair must stay unavailable.
        (snap / "export.done").unlink()
        dest = base / ".pairs" / saved["spec"]["generation"]
        dest.rename(tmp / "first")
        shard = snap / "ema-rank-00001.safetensors"
        shard.rename(tmp / "bad")
        restart = ExportQueue(primary, backup)
        restart.launch()
        restart.wait()
        assert restart.failed and pending(snap)
        try:
            restart.drain()
            raise AssertionError("failed drain was silent")
        except RuntimeError as exc:
            assert "EXPORT_FAILED" in str(exc)
        assert all(not (base / k / "step-00000008.safetensors").exists() for k in ("weights", "ema"))
        (tmp / "bad").rename(shard)
        # A child blocked before publication is killed and reaped on backpressure.
        blocked = ExportQueue(primary, backup)
        blocked.timeout_seconds = 0.1
        blocked.jobs = [snap]
        blocked.started = time.monotonic()
        blocked.child = subprocess.Popen([sys.executable, "-B", "-c", "import time; time.sleep(60)"])
        child = blocked.child
        blocked.wait()
        assert child.poll() is not None and blocked.failed and pending(snap)
        assert time.monotonic() - blocked.started < 6
        # Crash after just one link. Retry must install the second and publish both.
        (base / "ema/step-00000008.safetensors").unlink()
        restart.launch()
        restart.drain()
        compare(base, old / "checkpoints")
        (state / "step-9").mkdir()
        train.prune_state_checkpoints(state, 1)
        assert not snap.exists() and dest.exists()
        print("PASS restore, pin, cleanup, fallback, generation, retry")
    dist.barrier()
    cfg.update(async_snapshot_export=False, checkpoint_min_free_gib=0)
    del engine._last_checkpoint_step
    assert save() == primary
    assert (primary / "checkpoints/weights/latest.pt").exists()
    assert (primary / "checkpoints/ema/step-00000008.safetensors").exists()
    assert not (primary / "checkpoints/state/step-8/export-v1.json").exists()
    if not rank:
        legacy = primary / "checkpoints/state"
        (legacy / "step-9").mkdir()
        train.prune_state_checkpoints(legacy, 1)
        assert not (legacy / "step-8").exists()
        print("PASS sync rollback and legacy pruning")
    dist.destroy_process_group()


def simulate_256(tmp):
    from safetensors.torch import save_file
    sys.path.insert(0, str(ROOT / "optimizations"))
    from export_cpu import merge
    layout = [[2, [["cross", [3, 169], 507], ["end", [2], 2]]]]
    spec = dict(version=1, step=10000, updates=10000, decay=0.9999, world=256,
                generation=uuid.uuid4().hex, layout=hashlib.sha256(json.dumps(layout).encode()).hexdigest())
    module = dict(cross=torch.zeros(3, 169), end=torch.zeros(2), fixed=torch.tensor(17))
    values = torch.arange(512).float() * 1.25
    for rank in range(256):
        save_file({"0": values[rank*2:rank*2+2].clone()}, str(Zero2EMA._path(tmp, rank)),
                  metadata={"spec": json.dumps(spec, sort_keys=True), "rank": str(rank)})
    result = merge(tmp, layout, spec, module)
    assert torch.equal(result["cross"], values[:507].bfloat16().view(3, 169))
    assert torch.equal(result["end"], values[507:509].bfloat16())
    assert result["fixed"].item() == 17
    try:
        merge(tmp, layout, dict(spec, generation=uuid.uuid4().hex), module)
        raise AssertionError("wrong generation accepted")
    except ValueError as exc:
        assert "metadata" in str(exc)
    print("PASS 256 synthetic FP32 partitions, BF16, tail padding, generation")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        simulate_256(Path(tmp))
        torch.multiprocessing.start_processes(worker, args=(Path(tmp),), nprocs=2, start_method="fork")
