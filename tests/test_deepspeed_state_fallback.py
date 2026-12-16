"""CPU regression for ZeRO state -> pure checkpoint recovery, including rank-local errors."""
import ast
from contextlib import nullcontext
from datetime import timedelta
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from safetensors.torch import save_file
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from test_stage1_training_runtime import helper_namespace, SOURCE, TREE


def helpers():
    ns = helper_namespace(dist)
    names = {"latest_state_tag", "_ckpt_dir_size_gib", "_state_plan", "_resume_error",
             "_resume_deepspeed", "load_training_checkpoint"}
    nodes = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), ns)
    ns["_loud_phase"] = lambda *a, **kw: nullcontext()
    return ns


def write_shards(root, count):
    folder = root / "checkpoints/state/step-20000"
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        (folder / f"bf16_zero_pp_rank_{i}_mp_rank_00_optim_states.pt").write_bytes(b"x")


def test_zero2_shard_preflight():
    plan = helpers()["_state_plan"]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_shards(root, 160)
        directory = root / "checkpoints/state"
        assert plan(directory, True, 160)[0] == "step-20000"
        try:
            plan(directory, True, 128)
        except ValueError as exc:
            assert "160" in str(exc) and "128" in str(exc)
        else:
            raise AssertionError("must preflight a DP resize before loading optimizer state")


def run_rank(rank, tmp):
    root = Path(tmp)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=(root / "rdzv").as_uri(),
                            timeout=timedelta(seconds=45))
    try:
        resume = helpers()["_resume_deepspeed"]
        for case in ("resize", "missing", "partial", "ema_error", "success", "no_weights", "bad_keys"):
            out = root / case
            engines = []
            logger = Mock(spec=logging.Logger)

            def build():
                model = torch.nn.Linear(1, 1, bias=(case == "bad_keys" and rank == 1))
                master = torch.zeros(1)
                opt = SimpleNamespace(
                    dirty=False, single_partition_of_fp32_groups=[master],
                    real_dp_process_group=[dist.group.WORLD], round_robin_bit16_groups=[[model.weight]],
                    refresh_fp32_params=lambda: master.copy_(model.weight.detach().view(-1)))

                def load(*args, **kwargs):
                    opt.dirty = True
                    if case == "partial" and rank == 1:
                        raise RuntimeError("broken optimizer shard")
                    client = {"step": 20000, "samples_seen": 51200000}
                    if case == "ema_error":
                        client["zero2_ema"] = {"version": -1}
                    return "loaded", client

                engine = SimpleNamespace(module=model, device=torch.device("cpu"), optimizer=opt,
                                         zero_optimization_stage=lambda: 2, load_universal_checkpoint=lambda: False,
                                         was_step_applied=lambda: True, destroy=Mock(), load_checkpoint=Mock(side_effect=load))
                engines.append(engine)
                return engine, opt, opt, {}

            try:
                bundle, step, ema = resume(build, out, {"enabled": True}, logger)
            except FileNotFoundError:
                assert case == "no_weights"
                continue
            except RuntimeError as exc:
                assert case == "bad_keys" and "state_dict" in str(exc)
                continue
            assert case not in ("no_weights", "bad_keys")
            engine = bundle[0]
            assert step == 20000 and engine.giga_samples_seen == 51200000
            if case == "success":
                assert engine.optimizer.dirty and len(engines) == 1
                logger.warning.assert_not_called()
                continue
            assert "STATE_FALLBACK" in str(logger.warning.call_args_list)
            assert not engine.optimizer.dirty and engine.module.weight.item() == 7
            assert ema.updates == 0 and ema.shadow[0].item() == 7
            if case in ("partial", "ema_error"):
                assert len(engines) == 2
                engines[0].destroy.assert_called_once()
            else:
                engines[0].load_checkpoint.assert_not_called()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_collective_resume():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for case in ("resize", "missing", "partial", "ema_error", "success", "bad_keys"):
            out = root / case
            if case != "missing":
                write_shards(out, 3 if case in ("resize", "bad_keys") else 2)
            folder = out / "checkpoints/weights"
            folder.mkdir(parents=True)
            save_file({"weight": torch.tensor([[7.]])}, folder / "step-00020000.safetensors",
                      metadata={"step": "20000", "samples_seen": "51200000"})
        mp.spawn(run_rank, args=(tmp,), nprocs=2)
