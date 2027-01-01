"""FP32 EMA of ZeRO-2 master partitions. No collectives on the update path."""
import hashlib
import json
import logging
import uuid

import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file


class Zero2EMA:
    """Dense, ordinary data parallelism only. All ranks share checkpoint storage."""

    @classmethod
    def create(cls, engine, options, step, restored_dir=None, restored_spec=None):
        if not options or not options.get("enabled", False):
            return None
        if options["enabled"] is not True or options.get("sharded", True) is not True:
            raise ValueError("ema.enabled and ema.sharded must be true")
        if options.get("dtype", "float32") != "float32" or options.get("update_every", 1) != 1:
            raise ValueError("ZeRO-2 EMA requires float32 and update_every=1")
        decay = float(options.get("decay", 0.9999))
        if not 0 <= decay < 1:
            raise ValueError("ema.decay must be in [0, 1)")
        if engine.zero_optimization_stage() != 2 or not hasattr(engine, "was_step_applied"):
            raise ValueError("ema requires a DeepSpeed ZeRO-2 engine with was_step_applied()")
        ema = cls(engine, decay)
        if restored_spec is not None:
            ema._restore(restored_dir, step, restored_spec)
        if ema.rank == 0:
            logging.getLogger("giga_exp").info(
                "ZeRO-2 FP32 EMA %s step=%d updates=%d decay=%g rank0=%.1f MiB",
                "restored" if restored_spec is not None else "initialized from current master weights",
                step, ema.updates, decay, sum(t.numel() for t in ema.shadow) / 2**18)
        return ema

    def __init__(self, engine, decay):
        zero = engine.optimizer
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.decay, self.updates = decay, 0
        self.device = engine.device
        # Derive parameter order from the actual ZeRO flat buffers, never state_dict order.
        names = {id(p): name for name, p in engine.module.named_parameters()}
        masters = zero.single_partition_of_fp32_groups
        self.layout = []
        for group, master, pg in zip(zero.round_robin_bit16_groups, masters,
                                     zero.real_dp_process_group, strict=True):
            if dist.get_world_size(pg) != self.world or dist.get_rank(pg) != self.rank:
                raise ValueError("EMA requires all ZeRO groups to use the global DP rank order")
            if master.dtype != torch.float32 or master.ndim != 1 or master.device != self.device:
                raise ValueError("EMA requires local flat FP32 master weights without offload")
            entries = [(names[id(p)], tuple(p.shape), p.numel()) for p in group]
            if sum(n for _, _, n in entries) > master.numel() * self.world:
                raise ValueError("ZeRO master partition is smaller than the parameter group")
            self.layout.append((master.numel(), entries))
        self.signature = hashlib.sha256(json.dumps(self.layout).encode()).hexdigest()
        self.shadow = [p.detach().clone() for p in masters]

    @torch.no_grad()
    def update(self, engine):
        # DeepSpeed increments global_steps even on an overflow. Called once per GAS window.
        if not engine.was_step_applied():
            return
        for avg, param in zip(self.shadow, engine.optimizer.single_partition_of_fp32_groups, strict=True):
            avg.lerp_(param.detach(), 1.0 - self.decay)
        self.updates += 1

    def checkpoint_spec(self, step):
        # Identify this save even when an old step number is reused.
        generation = [uuid.uuid4().hex if self.rank == 0 else None]
        dist.broadcast_object_list(generation, src=0)
        return {"version": 1, "step": step, "world": self.world, "layout": self.signature,
                "decay": self.decay, "updates": self.updates, "generation": generation[0]}

    def _checked(self, operation, action):
        # One failed read/write must not let peers continue into the next collective.
        error = None
        try:
            action()
        except Exception as exc:
            error = exc
            logging.getLogger("giga_exp").exception("EMA %s failed on rank %d", operation, self.rank)
        failed = torch.tensor(int(error is not None), device=self.device)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        if failed.item():
            raise RuntimeError(f"EMA {operation} failed on at least one rank") from error

    @staticmethod
    def _path(directory, rank):
        return directory / f"ema-rank-{rank:05d}.safetensors"

    def _read(self, directory, rank, spec):
        return read_partition(directory, rank, spec, self.layout)

    def _restore(self, directory, step, spec):
        def load():
            if (spec["version"], spec["step"], spec["world"], spec["layout"], spec["decay"]) != (
                    1, step, self.world, self.signature, self.decay):
                raise ValueError("EMA version, step, DP layout or decay changed")
            for avg, saved in zip(self.shadow, self._read(directory, self.rank, spec), strict=True):
                avg.copy_(saved)
            self.updates = int(spec["updates"])
        self._checked("restore", load)

    def save_shard(self, directory, spec, atomic_write):
        def save_local():
            tensors = {str(i): avg.cpu() for i, avg in enumerate(self.shadow)}
            metadata = {"spec": json.dumps(spec, sort_keys=True), "rank": str(self.rank)}
            atomic_write(self._path(directory, self.rank),
                         lambda tmp: save_file(tensors, str(tmp), metadata=metadata))
        self._checked("save", save_local)

    def save(self, directory, target, spec, module, semantic, atomic_write):
        self.save_shard(directory, spec, atomic_write)

        def export():
            if self.rank != 0:
                return
            # Stream one FP32 partition at a time into flat CPU BF16 groups. Ignore tail padding.
            groups = [torch.empty(size * self.world, dtype=torch.bfloat16) for size, _ in self.layout]
            for rank in range(self.world):
                for flat, part in zip(groups, self._read(directory, rank, spec), strict=True):
                    flat.view(self.world, -1)[rank].copy_(part)
            state = {}
            for flat, (_, entries) in zip(groups, self.layout, strict=True):
                offset = 0
                for name, shape, size in entries:
                    state[name] = flat.narrow(0, offset, size).view(shape)
                    offset += size
            for name, tensor in module.state_dict().items():
                if name not in state:  # unchanged frozen parameters and persistent buffers
                    state[name] = tensor.detach().cpu()
            target.parent.mkdir(parents=True, exist_ok=True)
            meta = {"format": "pt", "step": str(spec["step"]), "ema": json.dumps(spec),
                    "giga_semantic_metadata": json.dumps(semantic, sort_keys=True)}
            atomic_write(target, lambda tmp: save_file(state, str(tmp), metadata=meta))
        self._checked("BF16 export", export)


def read_partition(directory, rank, spec, layout):
    with safe_open(Zero2EMA._path(directory, rank), framework="pt", device="cpu") as f:
        if f.metadata() != {"spec": json.dumps(spec, sort_keys=True), "rank": str(rank)}:
            raise ValueError(f"Mismatched EMA metadata on rank {rank}")
        if len(f.keys()) != len(layout):
            raise ValueError("EMA group count changed")
        for i, (size, _) in enumerate(layout):
            tensor = f.get_tensor(str(i))
            if tensor.dtype != torch.float32 or tensor.shape != (size,):
                raise ValueError(f"Invalid EMA group {i} on rank {rank}")
            yield tensor
