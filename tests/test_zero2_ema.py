"""torchrun --standalone --nproc-per-node=2 tests/test_zero2_ema.py [--bf16] [--production] [--cuda]"""
import logging
from pathlib import Path
import sys
import tempfile

import torch
import torch.distributed as dist
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optimizations.zero2_ema import Zero2EMA


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(5, 3)
        self.out = torch.nn.Linear(3, 1)
        self.register_buffer("counter", torch.tensor([7]))

    def forward(self, x):
        return self.out(self.layer(x))

    def semantic_metadata(self):
        return {"toy": True}


def new_engine():
    import deepspeed
    torch.manual_seed(7)
    model = Tiny()
    # Deliberately different from module order, with non-divisible lengths and padding.
    groups = [[model.out.weight, model.layer.weight], [model.out.bias, model.layer.bias]]
    if "--production" in sys.argv:
        from scripts.train.train_giga_exp import build_optimizer
        opt = build_optimizer(model, {"learning_rate": 0.01, "muon": {"enabled": False}})
    else:
        opt = torch.optim.AdamW([{"params": group} for group in groups], lr=0.01)
    cfg = {"train_micro_batch_size_per_gpu": 2, "gradient_accumulation_steps": 2,
           "bf16": {"enabled": "--bf16" in sys.argv}, "zero_allow_untested_optimizer": True,
           "zero_optimization": {"stage": 2, "overlap_comm": "--cuda" in sys.argv}}
    engine, *_ = deepspeed.initialize(model=model, optimizer=opt, config=cfg)
    return engine


def step(engine, i):
    for j in range(2):
        gen = torch.Generator().manual_seed(100 * i + dist.get_rank() * 10 + j)
        x = torch.randn(2, 5, generator=gen).to(engine.device, engine.module.layer.weight.dtype)
        engine.backward(engine(x).float().square().mean())
        engine.step()
        assert engine.was_step_applied() == (j == 1)


def check(directory):
    from scripts.train.train_giga_exp import load_training_checkpoint, save_training_snapshot
    cfg = {"enabled": True, "decay": 0.9999 if "--production" in sys.argv else 0.9}
    state_dir = directory / "checkpoints" / "state"
    engine = new_engine()
    engine.giga_data_cursor = {"completed": 2}
    assert Zero2EMA.create(engine, {}, 0) is None
    avg = Zero2EMA.create(engine, cfg, 0)
    oracle = [p.detach().double().clone() for p in engine.optimizer.single_partition_of_fp32_groups]
    avg.update(engine)  # no step applied
    assert avg.updates == 0
    for i in range(1, 5):
        step(engine, i)
        avg.update(engine)
        assert avg.updates == i
        for current, want, param in zip(avg.shadow, oracle, engine.optimizer.single_partition_of_fp32_groups):
            want.mul_(cfg["decay"]).add_(param.detach().double(), alpha=1.0 - cfg["decay"])
            torch.testing.assert_close(current.double(), want, rtol=1e-6, atol=1e-7)
        if i == 1:
            save_training_snapshot(engine, state_dir, directory, i, 8, None)
            legacy = new_engine()
            _, client = load_training_checkpoint(legacy, state_dir, "step-1")
            seeded = Zero2EMA.create(legacy, cfg, i, state_dir / "step-1", client.get("zero2_ema"))
            assert seeded.updates == 0
            for p, q in zip(seeded.shadow, legacy.optimizer.single_partition_of_fp32_groups):
                assert torch.equal(p, q) and p.data_ptr() != q.data_ptr()
        if i == 2:
            save_training_snapshot(engine, state_dir, directory, i, 16, avg)
            dist.barrier()
            weights = load_file(directory / "checkpoints/ema/step-00000002.safetensors")
            raw = load_file(directory / "checkpoints/weights/step-00000002.safetensors")
            assert weights.keys() == raw.keys() == engine.module.state_dict().keys()
            for key, tensor in engine.module.state_dict().items():
                assert torch.equal(raw[key], tensor.cpu())
            assert weights["counter"].item() == 7
            order = ([("layer.weight", "layer.bias", "out.weight", "out.bias")] if "--production" in sys.argv
                     else [("out.weight", "layer.weight"), ("out.bias", "layer.bias")])
            for expected, keys in zip(oracle, order, strict=True):
                pieces = [torch.empty_like(expected) for _ in range(dist.get_world_size())]
                dist.all_gather(pieces, expected)
                full = torch.cat(pieces).cpu().bfloat16()
                offset = 0
                for key in keys:
                    n = weights[key].numel()
                    assert weights[key].dtype == torch.bfloat16
                    assert torch.equal(weights[key].flatten(), full[offset:offset + n])
                    offset += n
            resumed = new_engine()
            _, client = load_training_checkpoint(resumed, state_dir, "step-2")
            spec = client["zero2_ema"]
            restored = Zero2EMA.create(resumed, cfg, i, state_dir / "step-2", spec)
        if i > 2:
            step(resumed, i)
            restored.update(resumed)
        if i >= 2:
            assert restored.updates == avg.updates
            assert all(torch.equal(a, b) for a, b in zip(avg.shadow, restored.shadow))
            assert all(torch.equal(a, b) for a, b in zip(engine.module.parameters(), resumed.module.parameters()))
    logging.disable(logging.CRITICAL)
    try:
        Zero2EMA.create(resumed, cfg, 2, state_dir / "step-2", dict(spec, layout="wrong"))
    except RuntimeError as exc:
        assert "EMA restore failed" in str(exc)
    else:
        raise AssertionError("incompatible EMA layout accepted")
    finally:
        logging.disable(logging.NOTSET)
    # Rank-local failure must fail consistently on both ranks.
    dist.barrier()
    if dist.get_rank() == 1:
        Zero2EMA._path(state_dir / "step-2", 1).unlink()
    dist.barrier()
    logging.disable(logging.CRITICAL)
    try:
        Zero2EMA.create(resumed, cfg, 2, state_dir / "step-2", spec)
    except RuntimeError as exc:
        assert "EMA restore failed" in str(exc)
    else:
        raise AssertionError("missing EMA shard accepted")
    finally:
        logging.disable(logging.NOTSET)


if __name__ == "__main__":
    import deepspeed
    deepspeed.ops.__compatible_ops__["deepspeed_shm_comm"] = False
    deepspeed.init_distributed(dist_backend="nccl" if "--cuda" in sys.argv else "gloo")
    assert dist.get_world_size() == 2
    with tempfile.TemporaryDirectory() as root:
        shared = [root]
        dist.broadcast_object_list(shared, src=0)
        check(Path(shared[0]))
        dist.barrier()
    if dist.get_rank() == 0:
        print("PASS ZeRO-2 EMA: reference, GAS, FP32 resume, legacy, BF16 export, missing shard")
    dist.destroy_process_group()
