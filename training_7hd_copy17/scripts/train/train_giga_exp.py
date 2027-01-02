"""Stage_1 Giga-Exp T2V/image flow-matching training."""
from __future__ import annotations

import argparse
import resource
import collections
import datetime
import hashlib
import json
import logging
import math
import os
import re
import shutil
import sys
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
THIRDPARTY = ROOT / "thirdparty"  # fa3 copied here (no symlink)
if str(THIRDPARTY) not in sys.path:
    sys.path.insert(0, str(THIRDPARTY))

# Consume the shell-selected configuration before importing tracking SDKs.
if __name__ == "__main__":
    from scripts.train.swanlab_config17 import training_config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage_1.yaml")
    _startup = training_config(ROOT / parser.parse_args().config)

import torch
import torch.distributed as dist
import swanlab
import wandb
import yaml
from tqdm.auto import tqdm
from diffusers import AutoencoderKLWan
from models.text_encoding import (build_tokenizer, build_text_encoder, encode_text,
                                  chat_format_prompts, text_encoder_metadata)

from data.lmdb_dataset import GigaLMDBDataset, collate_image_batch
from data.samplers.bucket_sampler import BucketBatchSampler
from models.giga_transformer import (GigaExpTransformer, apply_adaln_basis_migration,
                                     apply_mod_adaln_migration)
from models.wan5b_single_stream import Wan5BSingleStream
from models.model_factory import build_diffusion_model, mhc_config
from optimizations.mhc_monitoring import TrainingMonitor
from optimizations.sigma_monitoring import SigmaMonitor
from optimizations.timestep_sampling import TrainingSigmaSampler
from optimizations.distributed_backend import backend_name, validate_backend, FSDP2Engine, validation_context
from optimizations.training_profiler import TrainingProfiler
from optimizations.mhc_readout_monitoring import capture_readout_before_step, readout_update_metrics
from models.moe import apply_dense_to_moe_migration
import models.giga_transformer as _giga_transformer


def collate(batch):
    # decode 输出每样本已是 [C,T,H,W], collate 后 [B,C,T,H,W], Wan VAE 与模型直接可用, 不再 unsqueeze
    # 保持 numpy 传输 (collate_image_batch 的设计意图): torch tensor 经 mp queue 会写 /dev/shm
    # (float32 batch≈12.6MB), 8卡×4worker×4prefetch 贴满 shm 上限后 DataLoader 卡死;
    # numpy 走管道 pickle, 不触发 shm 分配。主进程侧再用 torch.from_numpy 转换。
    return collate_image_batch(batch)


def _data_error_category(exc):
    """DataLoader 异常归类: MediaError 自带 category; 其余走 video_decode 的分类兜底。

    corrupt/invalid_input/capacity/transient_io/deadline 视为可跳过的数据级错误,
    executor_bug (未知代码/环境 bug) 必须终止训练。
    """
    category = getattr(exc, "category", None)
    if category:
        return category
    try:
        from data.datasets.video_decode import media_error_category
        return media_error_category(exc)
    except Exception:
        return "executor_bug"


class TrainingDataStream:
    """Keep the requested batch cursor independent of DataLoader prefetching."""

    def __init__(self, data, sampler, training_cfg, logger, epoch=0, batch_offset=0):
        self.data, self.sampler = data, sampler
        self.training_cfg, self.logger = training_cfg, logger
        self.epoch, self.batch_offset = epoch, batch_offset
        self.loader = self.iterator = None
        self._start()

    def _start(self):
        self.sampler.set_start_batch(self.batch_offset, epoch=self.epoch)
        workers = int(self.training_cfg.get("num_workers", 4))
        kwargs = dict(num_workers=workers, collate_fn=collate)
        if workers:
            kwargs.update(prefetch_factor=4, persistent_workers=True,
                          timeout=float(self.training_cfg.get("dataloader_timeout_seconds", 180)))
        self.loader = torch.utils.data.DataLoader(self.data, batch_sampler=self.sampler, **kwargs)
        self.iterator = iter(self.loader)

    def next_batch(self):
        if self.batch_offset >= len(self.sampler):
            self.epoch += 1
            self.batch_offset = 0
            self.sampler.set_start_batch(0, epoch=self.epoch)
            self.iterator = iter(self.loader)
        # A failed request is skipped as well; prefetched tasks do not advance this cursor.
        self.batch_offset += 1
        return next(self.iterator)

    def state_dict(self, pending_batch=False):
        offset = self.batch_offset - int(pending_batch)
        if offset < 0:
            raise ValueError("Pending batch has no corresponding data cursor")
        return {"epoch": self.epoch, "batch_offset": offset,
                "sampler_signature": sampler_signature(self.sampler)}

    def close(self):
        iterator, loader = self.iterator, self.loader
        self.iterator = self.loader = None
        if iterator is None:
            return
        workers = list(getattr(iterator, "_workers", ()))
        if not workers:
            return
        # Force-close this iterator's own workers. Graceful PyTorch shutdown waits on
        # worker queues/events, which may be held by a worker stuck in I/O.
        import psutil
        from torch.utils.data._utils import signal_handling
        iterator._shutdown = True
        if iterator._worker_pids_set:
            signal_handling._remove_worker_pids(id(iterator))
            iterator._worker_pids_set = False
        descendants = []
        for worker in workers:
            try:
                descendants.extend(psutil.Process(worker.pid).children(recursive=True))
            except psutil.NoSuchProcess:
                pass
        for child in reversed(descendants):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        for worker in workers:
            if worker.is_alive():
                worker.kill()
        deadline = time.monotonic() + 5.0
        for worker in workers:
            worker.join(timeout=max(0.0, deadline - time.monotonic()))
        for queue in [*iterator._index_queues, iterator._worker_result_queue]:
            queue.cancel_join_thread()
            queue.close()
        loader._iterator = None
        alive = [worker.pid for worker in workers if worker.is_alive()]
        if alive:
            raise RuntimeError(f"DataLoader workers did not exit after SIGKILL: {alive}")

    def restart(self):
        self.close()
        self._start()
        self.logger.warning("DataLoader workers rebuilt at epoch=%d batch=%d", self.epoch, self.batch_offset)


def _fetch_mark(trace, label):
    # Linux thread counters only. No device queries or new log events.
    if trace is None:
        return
    try:
        r = resource.getrusage(resource.RUSAGE_THREAD)
        trace.append((label, time.perf_counter_ns(), time.thread_time_ns(),
                      r.ru_nvcsw, r.ru_nivcsw, r.ru_minflt, r.ru_majflt, r.ru_inblock))
    except Exception:
        pass


def next_training_batch(stream, device, logger, step, micro_idx, pending_batch=None, allow_empty=False, fetch_trace=None):
    """Synchronize failures before rebuilding workers or starting any backward."""
    batch, error, status = None, None, 0
    exhausted = False
    optional = getattr(stream, "optional_bos", False)
    if optional and pending_batch is not None and pending_batch.get('_optional_bos_padding'):
        pending_batch = None
    _fetch_mark(fetch_trace, "begin")
    read_started = time.perf_counter()
    try:
        batch = pending_batch if pending_batch is not None else stream.next_batch()
    except Exception as exc:
        error = exc
        if optional and _data_error_category(exc) == "quota_exhausted":
            exhausted = True
        elif "DataLoader timed out" in str(exc):
            status = 2
        else:
            status = 3 if _data_error_category(exc) == "executor_bug" else 1
        if exhausted:
            logger.debug("step=%d micro=%s local data quota exhausted; no decoded BOS batch", step, micro_idx)
        else:
            logger.warning("step=%d micro=%s batch read failed (status=%d): %s", step, micro_idx, status, exc)
    finally:
        stream.last_fetch_seconds = (time.perf_counter() - read_started) if pending_batch is None else 0.0
    _fetch_mark(fetch_trace, "read")
    flag = torch.tensor([status, int(not exhausted)] if optional else [status], device=device)
    _fetch_mark(fetch_trace, "tensor")
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    _fetch_mark(fetch_trace, "reduce")
    status = int(flag[0].item())
    _fetch_mark(fetch_trace, "item")
    if status == 3:
        raise RuntimeError("A rank encountered a fatal DataLoader error") from error
    if optional and status == 0 and exhausted:
        if not flag[1].item() and not allow_empty:
            logger.info("step=%d micro=%s all ranks exhausted PFS with no decoded BOS ready", step, micro_idx)
            stream.quota_exhausted = True
            return None
        return stream.padding_batch()
    if status and batch is not None and getattr(stream, "ready_first", False):
        stream.defer_batch(batch)
    if status == 2:
        recovery_error = None
        try:
            # Rebuild workers from each rank's committed cursor.
            stream.restart()
        except Exception as exc:
            recovery_error = exc
            logger.exception("DataLoader worker rebuild failed")
        flag.fill_(int(recovery_error is not None))
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if flag.item():
            raise RuntimeError("A rank could not rebuild its DataLoader workers") from recovery_error
    return None if status else batch


def make_training_data_stream(data, sampler, training_cfg, logger, epoch=0, batch_offset=0, resume_state=None):
    bos_async = getattr(data, "bos_config", {}).get("async_prefetch", {}).get("enabled", False)
    if bos_async:
        if not training_cfg.get("ready_data_pipeline", False):
            raise ValueError("BOS async_prefetch requires ready_data_pipeline=true")
        mode = data.bos_config.get("async_prefetch", {}).get("mode", "pfs_backed")
        if mode == "pfs_backed":
            from optimizations.opportunistic_bos import OptionalBosStream as BosReadyDataStream
        elif mode == "fixed_quota":
            from optimizations.bos_ready_stream import BosReadyDataStream
        else:
            raise ValueError(f"Unknown BOS async mode: {mode}")
        return BosReadyDataStream(data, sampler, training_cfg, logger, epoch=epoch,
                                  batch_offset=batch_offset, resume_state=resume_state,
                                  signature=sampler_signature(sampler))
    if training_cfg.get("ready_data_pipeline", False):
        from optimizations.ready_data_stream import ReadyDataStream
        return ReadyDataStream(data, sampler, training_cfg, logger, epoch=epoch,
                               batch_offset=batch_offset, resume_state=resume_state,
                               signature=sampler_signature(sampler))
    return TrainingDataStream(data, sampler, training_cfg, logger, epoch=epoch, batch_offset=batch_offset)


def _blue_print(message):
    """蓝色高亮提示: 只走 stdout (终端/console 可见), 不进 train.log, 文件日志保持纯文本。"""
    print(f"\033[1;34m{message}\033[0m", flush=True)


def _ckpt_dir_size_gib(tag_dir):
    """恢复前快速统计 checkpoint 目录大小 (只读元数据), 用于体量与耗时预估。"""
    try:
        total = 0
        for root, _, files in os.walk(tag_dir):
            for name in files:
                total += os.path.getsize(os.path.join(root, name))
        return total / 1024 ** 3
    except OSError:
        return 0.0


def _load_size_gib(path):
    """统计待加载权重的体量 (文件/目录, 只读元数据), 供加载进度心跳显示总量 GiB。"""
    p = Path(path)
    try:
        if p.is_file():
            return p.stat().st_size / 1024 ** 3
    except OSError:
        return 0.0
    return _ckpt_dir_size_gib(p)


@contextmanager
def _loud_phase(rank, logger, title, hint="", every_s=60):
    """长时间静默阶段 (DeepSpeed 初始化 / checkpoint 恢复) 的蓝色高亮 + 心跳进度。

    仅 rank0 向 stdout 打蓝色提示, 心跳每分钟播报一次已等待时长;
    全部 rank 通过 logger 记纯文本; 心跳线程只做播报, 不参与任何集合通信。
    """
    start = time.time()
    logger.info("%s 开始 %s", title, hint)
    if rank == 0:
        _blue_print(f"▶️ {title} 开始 {hint}")
    stop = threading.Event()

    def heartbeat():
        waited = every_s
        while not stop.wait(every_s):
            _blue_print(f"⏳ {title} 仍在进行: 已等待 {waited // 60} 分 {waited % 60:02d} 秒")
            waited += every_s

    thread = threading.Thread(target=heartbeat, daemon=True)
    if rank == 0:
        thread.start()
    succeeded = False
    try:
        yield
        succeeded = True
    finally:
        stop.set()
        elapsed = time.time() - start
        status = "完成" if succeeded else "失败"
        log = logger.info if succeeded else logger.error
        log("%s %s, 耗时 %.0f 秒", title, status, elapsed)
        if rank == 0:
            thread.join(timeout=5)
            icon = "✅" if succeeded else "❌"
            _blue_print(f"{icon} {title} {status}, 耗时 {elapsed / 60:.1f} 分钟")


def parse_muon_lr(value, base_lr):
    """muon.learning_rate 支持 '3x' 系数 (相对 AdamW base lr) 或绝对数值。"""
    if isinstance(value, str):
        s = value.strip().lower()
        if s.endswith("x"):
            return base_lr * float(s[:-1])
        return float(s)
    return float(value)


class MuonAdamW(torch.optim.Optimizer):
    """单优化器封装：hidden 2D 矩阵用 Muon (match_rms_adamw), 输出头/1D 参数用 AdamW。

    - Muon 只作用于 hidden Linear 权重; out 头/bias/norm 按 torch 官方建议走 AdamW
    - match_rms_adamw 下 update RMS ≈ 0.2*lr, 实测需 3~5x AdamW lr (muon learning_rate 单独设置)
    - 每个 group 记录 _lr_scale, set_lr 按 base lr × scale 写入, warmup/cosine 对两类参数同步生效
    """

    def __init__(self, matrix_params, non_matrix_params, muon_cfg, adam_cfg, lr):
        self.muon = self.adam = None
        self.adam_impl = {key: adam_cfg[key] for key in ("fused", "foreach") if key in adam_cfg}
        self.matrix_shapes = [tuple(p.shape) for p in matrix_params]
        muon_lr = parse_muon_lr(muon_cfg.get("learning_rate", lr), lr)
        if matrix_params and muon_cfg.get("enabled", True) and hasattr(torch.optim, "Muon"):
            if any(p.ndim != 2 for p in matrix_params):
                raise ValueError("Muon 只支持 2D 参数")
            self.muon = torch.optim.Muon(
                matrix_params, lr=muon_lr,
                momentum=float(muon_cfg.get("momentum", 0.95)),
                weight_decay=float(muon_cfg.get("weight_decay", 0.0)),
                adjust_lr_fn=muon_cfg.get("adjust_lr_fn", "match_rms_adamw"))
        elif matrix_params and muon_cfg.get("enabled", True):
            print("⚠️  torch.optim.Muon 不可用, matrix 参数回退 AdamW", flush=True)
        if self.muon is None and matrix_params:
            self.adam = torch.optim.AdamW(
                matrix_params + non_matrix_params, lr=lr,
                betas=tuple(adam_cfg.get("betas", [0.9, 0.95])), eps=float(adam_cfg.get("epsilon", 1e-8)),
                weight_decay=float(adam_cfg.get("weight_decay", 0.0)), **self.adam_impl)
        elif non_matrix_params:
            self.adam = torch.optim.AdamW(
                non_matrix_params, lr=lr,
                betas=tuple(adam_cfg.get("betas", [0.9, 0.95])), eps=float(adam_cfg.get("epsilon", 1e-8)),
                weight_decay=float(adam_cfg.get("weight_decay", 0.0)), **self.adam_impl)
        groups = (self.muon.param_groups if self.muon else []) + (self.adam.param_groups if self.adam else [])
        for group in groups:
            group["_lr_scale"] = group["lr"] / lr  # muon group 可能是独立 lr, 记录相对 base lr 的比例
        params = [p for g in groups for p in g["params"]]
        super().__init__(params, {})
        self.param_groups = groups

    @torch.no_grad()
    def _step_partitioned_muon(self):
        from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz

        group = self.muon.param_groups[0]
        shard = group["params"][0]
        if shard.grad is None:
            return
        world = dist.get_world_size()
        rank = dist.get_rank()
        gradient_parts = [torch.empty_like(shard.grad) for _ in range(world)]
        dist.all_gather(gradient_parts, shard.grad.contiguous())
        gradient = torch.cat(gradient_parts)
        state = self.muon.state[shard]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(shard)
        momentum_shard = state["momentum_buffer"]
        momentum_parts = [torch.empty_like(momentum_shard) for _ in range(world)]
        dist.all_gather(momentum_parts, momentum_shard.contiguous())
        momentum = torch.cat(momentum_parts)

        offset = 0
        start = rank * shard.numel()
        end = start + shard.numel()
        shard.mul_(1 - group["lr"] * group["weight_decay"])
        coefficient = group["momentum"]
        for shape in self.matrix_shapes:
            size = shape[0] * shape[1]
            grad_matrix = gradient.narrow(0, offset, size).view(shape)
            momentum_matrix = momentum.narrow(0, offset, size).view(shape)
            momentum_matrix.lerp_(grad_matrix, 1 - coefficient)
            update = grad_matrix.lerp(momentum_matrix, coefficient) if group["nesterov"] else momentum_matrix
            update = _zeropower_via_newtonschulz(update, group["ns_coefficients"], group["ns_steps"], group["eps"])
            adjusted_lr = _adjust_lr(group["lr"], group["adjust_lr_fn"], shape)
            overlap_start = max(start, offset)
            overlap_end = min(end, offset + size)
            if overlap_start < overlap_end:
                shard.narrow(0, overlap_start - start, overlap_end - overlap_start).sub_(
                    update.reshape(-1).narrow(0, overlap_start - offset, overlap_end - overlap_start).float() * adjusted_lr
                )
            offset += size
        momentum_shard.copy_(momentum.narrow(0, start, shard.numel()))

    def step(self, closure=None):
        loss = None
        if self.muon is not None:
            muon_param = self.muon.param_groups[0]["params"][0]
            if muon_param.ndim == 1:
                self._step_partitioned_muon()
            else:
                loss = self.muon.step(closure)
        if self.adam is not None:
            current = self.adam.step(closure)
            loss = current if current is not None else loss
        return loss

    def zero_grad(self, set_to_none=True):
        for optimizer in (self.muon, self.adam):
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"muon": self.muon.state_dict() if self.muon else None,
                "adam": self.adam.state_dict() if self.adam else None}

    def load_state_dict(self, state_dict):
        if self.muon and state_dict.get("muon"):
            self.muon.load_state_dict(state_dict["muon"])
        if self.adam and state_dict.get("adam"):
            adam = state_dict["adam"]
            if self.adam_impl:
                # Torch chooses the device for step tensors from the incoming group flags.
                groups = [dict(group, **self.adam_impl) for group in adam["param_groups"]]
                adam = dict(adam, param_groups=groups)
            self.adam.load_state_dict(adam)
        # PyTorch replaces the inner optimizers' group dictionaries when loading.
        self.param_groups = [group for opt in (self.muon, self.adam) if opt is not None
                             for group in opt.param_groups]


def build_optimizer(model, cfg):
    """hidden 2D 矩阵 → Muon; 输出头 (out.*) 与 1D 参数 → AdamW。"""
    matrix, rest = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        head = name.startswith("out.")
        (rest if head or parameter.ndim != 2 else matrix).append(parameter)
    lr = float(cfg.get("learning_rate", 1e-4))
    return MuonAdamW(matrix, rest, cfg.get("muon", {}), cfg.get("adam", {}), lr)


def build_deepspeed_config(cfg, world_size):
    ds_config_path = Path(cfg["distributed"]["config"])
    if not ds_config_path.is_absolute():
        ds_config_path = ROOT / ds_config_path
    ds_config = json.loads(ds_config_path.read_text())
    ds_config["train_micro_batch_size_per_gpu"] = int(cfg["training"]["batch_size_per_device"])
    ds_config["gradient_accumulation_steps"] = int(cfg["training"].get("gradient_accumulation_steps", 1))
    ds_config["train_batch_size"] = ds_config["train_micro_batch_size_per_gpu"] * ds_config["gradient_accumulation_steps"] * world_size
    overrides = cfg["distributed"].get("zero_optimization")
    if overrides:
        ds_config["zero_optimization"].update(overrides)
    if "prescale_gradients" in cfg["distributed"]:
        ds_config["prescale_gradients"] = cfg["distributed"]["prescale_gradients"]
    return ds_config


def order_microbatches(window, lookahead_text, tokenize, prepare=None):
    """Keep each batch, cursor, CFG decision and random draws together within one update."""
    from types import SimpleNamespace

    plan = []
    for index, (batch, cursor) in enumerate(window):
        cached = lookahead_text if index == 0 else None
        tokens = None if cached is not None else tokenize(batch["captions"], cursor)
        length = cached[0].shape[1] if cached is not None else tokens[0].attention_mask.shape[1]
        h, w = batch["pixel_values"].shape[-2:]
        # Do the frozen VAE sampling, sigma and noise draws in original data order.
        plan.append(SimpleNamespace(cost=h * w // 256 + length, batch=batch, cursor=cursor,
                                    tokens=tokens, cached=cached, source_index=index,
                                    inputs=prepare(batch) if prepare is not None else None))
    return sorted(plan, key=lambda item: item.cost)


def prefetch_microbatches(fetch, grad_accum, precise, tokenize):
    """Keep raw requests for admission and stage only the next update's CPU work."""
    from collections import deque

    requests = deque()
    for slot in range(grad_accum if precise else 1):
        # The first slot detects global exhaustion, later slots allow BOS padding.
        request = fetch(slot if precise else grad_accum)
        requests.append(request)
        if request[0] is None:
            # Let admission process this skip and refill before sorting.
            return requests, None, None
    if not precise:
        return requests, None, requests[0][:2]
    plan = order_microbatches([r[:2] for r in requests], None, tokenize)
    return requests, plan, (plan[0].batch, plan[0].cursor)


def sample_loss_scale(local_samples, grad_accum, device):
    """Scale a local sum so DeepSpeed's GAS and DP averages give the global sample mean."""
    count = torch.tensor(local_samples, device=device, dtype=torch.int64)
    dist.all_reduce(count)
    return (grad_accum * dist.get_world_size()) / count.float()


def set_lr(optimizer, engine_optimizer, step, training_cfg):
    """Warmup + cosine; 同时写入 wrapper 与 DeepSpeed ZeroOptimizer 的 param_groups, 按 group 的 _lr_scale 缩放."""
    import math
    base = float(training_cfg.get("learning_rate", 1e-4))
    minimum = float(training_cfg.get("min_learning_rate", 0.0))
    if not 0.0 <= minimum <= base:
        raise ValueError("min_learning_rate must be between 0 and learning_rate")
    warmup = int(training_cfg.get("lr_warmup_steps", 0))
    origin = int(training_cfg.get("_lr_origin_step", 0))
    step -= origin
    total = int(training_cfg["total_steps"]) - origin
    if warmup > 0 and step <= warmup:
        lr = base * step / warmup
    else:
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        lr = minimum + (base - minimum) * 0.5 * (1 + math.cos(math.pi * progress))
    for group in optimizer.param_groups:
        group["lr"] = lr * float(group.get("_lr_scale", 1.0))
    for group in engine_optimizer.param_groups:
        group["lr"] = lr * float(group.get("_lr_scale", 1.0))
    return lr


def setup_logging(output_dir, rank):
    run_log_dir = Path(os.environ.get("GIGA_RUN_LOG_DIR", output_dir / "logs" / "manual"))
    run_log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("giga_exp")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    console.addFilter(lambda record: not getattr(record, "file_only", False))
    logger.addHandler(console)
    if rank == 0:
        file_handler = logging.FileHandler(run_log_dir / "train.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        (run_log_dir / "run_env.txt").write_text(
            "\n".join(f"{key}={value}" for key, value in sorted(os.environ.items()) if key.startswith(("WORLD", "RANK", "LOCAL", "MASTER", "GIGA_"))) + "\n",
            encoding="utf-8",
        )
    else:
        file_handler = logging.FileHandler(run_log_dir / f"train_rank{rank}.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def _dist_rank():
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def _semantic_metadata(model):
    metadata = model.semantic_metadata()
    if hasattr(model, "giga_text_encoder_metadata"):
        metadata["text_encoder"] = model.giga_text_encoder_metadata
    return metadata


def _warn_semantic_mismatch(model, metadata, source, logger=None):
    if _dist_rank() != 0:
        return
    logger = logger or logging.getLogger("giga_exp")
    current = _semantic_metadata(model)
    if not isinstance(metadata, dict) or not metadata:
        message = f"checkpoint semantic metadata missing/unknown: {source}"
    else:
        differences = []
        for key in sorted(set(current) | set(metadata)):
            if current.get(key) != metadata.get(key):
                differences.append(f"{key}: old={metadata.get(key)!r}, current={current.get(key)!r}")
        if not differences:
            return
        message = f"checkpoint semantic metadata mismatch ({source}): " + "; ".join(differences)
    logger.warning(message)
    print(f"\033[1;31m{message}\033[0m", flush=True)


def _read_checkpoint_metadata(path):
    if path.suffix == ".safetensors":
        from safetensors import safe_open
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
        if metadata.get("giga_semantic_metadata"):
            metadata["giga_semantic_metadata"] = json.loads(metadata["giga_semantic_metadata"])
        if metadata.get("data_cursor"):
            metadata["data_cursor"] = json.loads(metadata["data_cursor"])
        return metadata
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        return {}
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    stamp = metadata.get("weights_stamp")
    if stamp and stamp != [path.stat().st_size, path.stat().st_mtime_ns]:
        raise ValueError(f"Weight/metadata publication incomplete: {path}")
    return metadata


def _read_weight_metadata(path):
    return _read_checkpoint_metadata(path).get("giga_semantic_metadata")


def load_training_checkpoint(engine, checkpoint_dir, tag):
    load_path, client_state = engine.load_checkpoint(
        str(checkpoint_dir), tag=tag, load_optimizer_states=True, load_lr_scheduler_states=True)
    if not load_path:
        raise RuntimeError("load_checkpoint 返回空路径")
    client_state = client_state or {}
    engine.giga_samples_seen = int(client_state.get("samples_seen", 0))
    engine.giga_data_cursor = client_state.get("data_cursor")
    engine.giga_resume_from_output = True
    _warn_semantic_mismatch(engine.module, client_state.get("giga_semantic_metadata"), f"DeepSpeed {tag}")
    return load_path, client_state


def atomic_write(path, writer):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        writer(temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_torch_weights(state, target, metadata):
    def publish(temporary):
        torch.save(state, temporary)
        # Publish the sidecar first. Readers reject an old/new mixed pair by its stamp.
        progress = dict(metadata, weights_stamp=[temporary.stat().st_size, temporary.stat().st_mtime_ns])
        atomic_write(target.with_suffix(".json"), lambda p: p.write_text(json.dumps(progress, sort_keys=True)))
    atomic_write(target, publish)


def _resume_swanlab(logger, api_key, **options):
    from swanlab.exceptions import AuthenticationError

    # Only the login request is safe to repeat. A failed init may already
    # have reached the server even when has_run() is still false.
    for attempt in range(3):
        if swanlab.has_run():
            raise RuntimeError("SwanLab run already active")
        try:
            if not swanlab.login(api_key=api_key, relogin=True, save=False, timeout=10):
                raise RuntimeError("SwanLab login unavailable")
            break
        except AuthenticationError:
            if attempt == 2 or swanlab.has_run():
                raise
            delay = (1, 3)[attempt]
            logger.warning("SwanLab AuthenticationError before init, retry in %ds", delay)
            time.sleep(delay)
    if swanlab.has_run():
        raise RuntimeError("SwanLab run already active")
    return swanlab.init(mode="online", resume="must", **options)


def swanlab_run_identity(run_file, options, step):
    previous = json.loads(run_file.read_text()).get("id") if run_file.exists() else None
    fresh = bool(options.get("new_run_on_restart", False))
    run_id = uuid.uuid4().hex[:20] if fresh or not previous else previous
    name = options["name"] + (f"-s{step}-{run_id[:6]}" if fresh else "")
    record = {"id": run_id, "resume_step": int(step), "previous_id": previous}
    atomic_write(run_file, lambda path: path.write_text(json.dumps(record)))
    return run_id, name


def sampler_signature(sampler):
    steps = len(sampler)
    spec = {key: getattr(sampler, key, None) for key in
            ("seed", "world_size", "batch_size", "bucket_batch_sizes", "weights", "randomize_order_on_start", "max_repeat_per_epoch")}
    spec["bucket_counts"] = {key: len(value) for key, value in getattr(sampler, "bucket_indices", {}).items()}
    spec["steps_per_epoch"] = steps
    if hasattr(sampler,"plan_id"):
        spec["cached185"] = sampler.plan_id
    if getattr(sampler, "optional_bos_policy", None) is not None:
        spec["optional_bos_policy"] = sampler.optional_bos_policy
    if getattr(sampler, "bos_index_fingerprint", None) is not None:
        spec["bos_index_fingerprint"] = sampler.bos_index_fingerprint
    if getattr(sampler, "tar_locality_order", None) is not None:
        spec["tar_locality_order"] = sampler.tar_locality_order
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def restore_data_cursor(engine, sampler, step, grad_accum, logger, bos_resume_policy="strict"):
    if bos_resume_policy not in ("strict", "step"):
        raise ValueError("training.bos_resume_policy must be strict or step")

    def approximate_bos_cursor():
        if bos_resume_policy != "step":
            raise ValueError("BOS mixed dataset has no compatible saved cursor; set training.bos_resume_policy=step to accept approximate resume")
        epoch, offset = divmod(step * grad_accum, len(sampler))
        engine.giga_data_cursor = None
        engine.giga_ready_resume_state = None
        logger.warning("BOS_CURSOR_APPROXIMATE data_step=%d grad_accum=%d epoch=%d batch=%d: current PFS+BOS plan prefix treated as consumed; old out-of-order state discarded; omissions/repeats possible", step, grad_accum, epoch, offset)
        return epoch, offset
    cursor = getattr(engine, "giga_data_cursor", None)
    bos_strict_resume = getattr(sampler, "bos_index_fingerprint", None) is not None and step > 0
    if isinstance(cursor, dict) and cursor.get("version") == 2:
        if getattr(engine, "giga_ready_pipeline_enabled", False):
            from optimizations.ready_data_stream import select_data_state
            selected = select_data_state(cursor, sampler_signature(sampler), _dist_rank(),
                                         dist.get_world_size() if checkpoint_distributed() else 1,
                                         expected_epoch_length=len(sampler))
            if selected is not None:
                engine.giga_ready_resume_state = selected
                logger.info("恢复本 rank 的 ready-first 数据游标: epoch=%d frontier=%d",
                            selected["epoch"], selected["batch_offset"])
                return int(selected["epoch"]), int(selected["batch_offset"])
        if bos_strict_resume:
            return approximate_bos_cursor()
        logger.warning("ready-first 游标与当前 pipeline/卡数/采样配置不兼容；按 step 估算位置")
        return divmod(step * grad_accum, len(sampler))
    if cursor:
        epoch, offset = int(cursor["epoch"]), int(cursor["batch_offset"])
        if epoch < 0 or not 0 <= offset <= len(sampler):
            raise ValueError(f"Invalid saved data cursor: {cursor}")
        if cursor.get("sampler_signature") == sampler_signature(sampler):
            logger.info("恢复实际数据游标: epoch=%d batch=%d", epoch, offset)
            return epoch, offset
        if bos_strict_resume:
            return approximate_bos_cursor()
        logger.warning("采样配置/卡数/数据量已变化，旧数据游标不兼容；按 step 估算位置，不能保证精确续读")
    elif step:
        if bos_strict_resume:
            return approximate_bos_cursor()
        logger.warning("旧 checkpoint 没有实际数据游标；按 step 估算位置，历史跳样本无法重建")
    return divmod(step * grad_accum, len(sampler))


def save_pure_weights(engine, output_dir, step):
    full_state = engine.full_weights() if hasattr(engine, "full_weights") else None
    if _dist_rank() != 0:
        return
    weight_dir = output_dir / "checkpoints" / "weights"
    weight_dir.mkdir(parents=True, exist_ok=True)
    state = full_state if full_state is not None else {key: value.detach().cpu() for key, value in engine.module.state_dict().items()}
    semantic = _semantic_metadata(engine.module)
    progress_metadata = {"step": step, "samples_seen": int(getattr(engine, "giga_samples_seen", 0)),
                         "data_cursor": getattr(engine, "giga_data_cursor", None),
                         "giga_semantic_metadata": semantic}
    target = weight_dir / f"step-{step:08d}.safetensors"
    try:
        from safetensors.torch import save_file
        metadata = {"format": "pt", "step": str(step),
                    "samples_seen": str(progress_metadata["samples_seen"]),
                    "giga_semantic_metadata": json.dumps(semantic, sort_keys=True)}
        if progress_metadata["data_cursor"] is not None:
            metadata["data_cursor"] = json.dumps(progress_metadata["data_cursor"], sort_keys=True)
        atomic_write(target, lambda p: save_file(state, str(p), metadata=metadata))
    except ImportError:
        target = target.with_suffix(".pt")
        save_torch_weights(state, target, progress_metadata)
    save_torch_weights(state, weight_dir / "latest.pt", progress_metadata)


def save_training_snapshot(engine, checkpoint_dir, output_dir, step, samples_seen, ema,
                           *, training=None, prepare_cursor=None):
    asynchronous = bool(training and training.get("async_snapshot_export") is True)
    enabled = bool(training and training.get("checkpoint_fallback_root"))
    if asynchronous:
        from optimizations.snapshot_export import validate_local, seal
        if not enabled or ema is None or not hasattr(engine, "_snapshot_exports"):
            raise ValueError("async_snapshot_export requires staged ZeRO-2 EMA checkpoints")
    if enabled:
        from optimizations.checkpoint_storage import collective, save_engine, save_with_fallback
        if getattr(engine, "_last_checkpoint_step", None) == step:
            return engine._last_checkpoint_root

    tag = f"step-{step}"
    state = {"step": step, "samples_seen": samples_seen, "giga_semantic_metadata": _semantic_metadata(engine.module)}
    if ema is not None:
        state["zero2_ema"] = ema.checkpoint_spec(step)

    def write(root, stage):
        run = collective if enabled else lambda action: action()
        if prepare_cursor:
            prepare_cursor(root, run)
        state["data_cursor"] = engine.giga_data_cursor
        directory = stage / "checkpoints" / "state" if enabled else checkpoint_dir
        if enabled:
            run(lambda: save_engine(engine, directory, tag, state, validate=asynchronous))
        else:
            engine.save_checkpoint(str(directory), tag=tag, client_state=state)
        if asynchronous:
            snapshot = directory / tag
            run(lambda: ema.save_shard(snapshot, state["zero2_ema"], atomic_write))
            run(lambda: validate_local(snapshot, state, ema))
            run(lambda: seal(snapshot, state, ema, atomic_write))
            return
        run(lambda: save_pure_weights(engine, stage, step))
        if ema is not None:
            target = stage / "checkpoints" / "ema" / f"step-{step:08d}.safetensors"
            run(lambda: ema.save(directory / tag, target, state["zero2_ema"], engine.module,
                                 state["giga_semantic_metadata"], atomic_write))

    if enabled:
        root = save_with_fallback(output_dir, training, step, write)
        engine._last_checkpoint_step, engine._last_checkpoint_root = step, root
        if asynchronous:
            collective(lambda: engine._snapshot_exports.launch() if _dist_rank() == 0 else None)
        return root
    write(output_dir, output_dir)
    return output_dir


def prune_state_checkpoints(checkpoint_dir, keep):
    """state 完整 checkpoint 只保留最近 keep 个, 纯 weights 快照不清理。"""
    if keep <= 0:
        return
    tags = sorted((int(p.name.removeprefix("step-")), p) for p in checkpoint_dir.glob("step-*") if p.is_dir())
    from optimizations.snapshot_export import pending
    for _, path in tags[:-keep]:
        try:
            if pending(path):
                logging.getLogger("giga_exp").warning("EXPORT_PIN %s", path)
                continue
        except Exception:
            logging.getLogger("giga_exp").exception("EXPORT_PIN unreadable %s", path)
            continue
        shutil.rmtree(path, ignore_errors=True)
        logging.getLogger("giga_exp").info("🧹 已清理旧 state checkpoint: %s", path.name)


def latest_state_tag(checkpoint_dir):
    tags = []
    for path in checkpoint_dir.glob("step-*"):
        if path.is_dir():
            try:
                tags.append((int(path.name.removeprefix("step-")), path.name))
            except ValueError:
                pass
    return max(tags)[1] if tags else None


def _report_mod_adaln_migration(migration, logger=None):
    """mod-adaln 迁移结果播报 (rank0): 拷贝继承 / 随机初始化 / 孤儿双分支三种情况。"""
    if _dist_rank() != 0:
        return
    logger = logger or logging.getLogger("giga_exp")
    if migration["copied"]:
        message = (f"⚠️ mod-adaln: checkpoint 缺少 mod_img/mod_txt 双分支权重, "
                   f"已把旧 blocks.*.mod.* 拷贝初始化到两个分支 (层 {migration['copied']})。"
                   f"拷贝复用而非权重共享: step0 forward 与 shared AdaLN 完全等价, 训练后两分支独立分化")
        logger.warning(message)
        print(f"\033[1;33m{message}\033[0m", flush=True)
    if migration["missing"]:
        message = (f"⚠️ mod-adaln: 层 {migration['missing']} 的 mod_img/mod_txt 在 checkpoint 中不存在"
                   f"且无旧 mod.* 可拷贝, 这部分保持重新随机初始化")
        logger.warning(message)
        print(f"\033[1;31m{message}\033[0m", flush=True)
    if migration["orphan_dual"]:
        message = (f"⚠️ mod-adaln: checkpoint 含 dual-branch AdaLN 权重 (层 {migration['orphan_dual']}) "
                   f"但模型为 shared mod (yaml model.mod_adaln 未开启), mod.* 保持随机初始化 — "
                   f"如需继承请在 config 的 model 下设置 mod_adaln: true")
        logger.warning(message)
        print(f"\033[1;31m{message}\033[0m", flush=True)


def _report_text_trans_reinit(model, state, logger=None):
    """yaml 开启 text_trans 但 ckpt 无 text_refiner.* 权重 → 保持恒等映射零初始化并警告 (rank0)。

    TextRefiner 残差支路输出层零初始化, 初始 forward 为恒等映射:
    step0 行为与原版逐位一致, 后续训练平滑增量学习 (MOSS-Image 热启动方案)。"""
    if _dist_rank() != 0:
        return
    refiner_keys = [key for key in model.state_dict() if key.startswith("text_refiner.")]
    if not refiner_keys or any(key in state for key in refiner_keys):
        return
    logger = logger or logging.getLogger("giga_exp")
    params = sum(p.numel() for name, p in model.named_parameters() if name.startswith("text_refiner."))
    message = (f"⚠️ text_trans: checkpoint 缺少 text_refiner.* 权重但 yaml model.text_trans 已开启, "
               f"{len(refiner_keys)} 个 tensor / {params / 1e6:.2f}M 参数保持恒等映射零初始化 "
               f"(step0 forward 与原版一致, 平滑增量学习)")
    logger.warning(message)
    print(f"\033[1;33m{message}\033[0m", flush=True)


def _report_image_pre_reinit(model, state, logger=None):
    """yaml 开启 image_pre_layers 但 ckpt 无 image_pre_blocks.* 权重 → 保持恒等初始化并警告 (rank0)。

    image-only 前置块 res_scale=0 恒等初始化, 初始 forward 为恒等映射: step0 行为与
    无前置块版本逐位一致 (FLUX.3 Klein 风格结构增量, 旧 ckpt 平滑热启动)。"""
    if _dist_rank() != 0:
        return
    pre_keys = [key for key in model.state_dict() if key.startswith("image_pre_blocks.")]
    if not pre_keys or any(key in state for key in pre_keys):
        return
    logger = logger or logging.getLogger("giga_exp")
    params = sum(p.numel() for name, p in model.named_parameters() if name.startswith("image_pre_blocks."))
    n_pre = getattr(model, "image_pre_layers", len([k for k in pre_keys if k.endswith("res_scale")])) or 0
    message = (f"⚠️ image_pre_layers={n_pre}: checkpoint 缺少 image_pre_blocks.* 权重但 yaml 已开启, "
               f"{len(pre_keys)} 个 tensor / {params / 1e6:.2f}M 参数保持恒等初始化 "
               f"(res_scale=0, step0 forward 与无前置块版本一致, 平滑增量学习)")
    logger.warning(message)
    print(f"\033[1;33m{message}\033[0m", flush=True)


def _report_moe_dense_upcycle(migration, logger=None):
    """dense→MoE 热启动迁移播报 (rank0): dense FFN 拷贝到全部 experts (强制均衡初始化)。"""
    if _dist_rank() != 0:
        return
    logger = logger or logging.getLogger("giga_exp")
    if not migration.get("model_moe") or migration.get("already_moe"):
        return
    if migration["upcycled"]:
        message = (f"⚠️ moe-upcycle: dense ckpt 的每层 FFN 已拷贝到全部 experts "
                   f"(强制均衡初始化, {len(migration['upcycled'])} 层); router gate 保持随机初始化, "
                   f"RoutingSchedule phase A 强制均衡路由启动, 各 expert 均匀分化")
        logger.warning(message)
        print(f"\033[1;33m{message}\033[0m", flush=True)


def _report_adaln_basis_migration(migration, logger=None):
    """basis (r=64 共享基) 迁移结果播报 (rank0): 低秩转换 / 已是 basis / 非 basis 模型回退。"""
    if _dist_rank() != 0:
        return
    logger = logger or logging.getLogger("giga_exp")
    if migration["converted"]:
        message = (f"⚠️ adaln-basis: checkpoint 为旧 {migration['source']} 全秩 AdaLN, "
                   f"已低秩转换到共享基结构 (rank={migration['rank']}, "
                   f"捕获差异能量 {migration['energy']:.1%}, 层 {len(migration['layers'])} 个)。"
                   f"调制输出误差 ~{max(0.0, (1 - migration['energy']) ** 0.5):.1%} RMS, 先转换再训练")
        logger.warning(message)
        print(f"\033[1;31m{message}\033[0m", flush=True)
    elif migration["source"] == "basis":
        message = "adaln-basis: checkpoint 已是共享基结构, 直接加载"
        logger.info(message)
        print(f"\033[1;32m{message}\033[0m", flush=True)


def _report_patchify_reinit(model, state, current, matched, metadata, logger=None):
    """patchify 配置变化 → patchify 入口/出口层无法继承时红字警告 (rank0)。

    兼容语义: shape 匹配的参数全部正常继承 (其他保留), patchify 入口/出口
    (patch_in.weight / out.weight / out.bias) 保持重新随机初始化 (这部分重新弄)。"""
    if _dist_rank() != 0:
        return
    dropped = [key for key in ("patch_in.weight", "out.weight", "out.bias")
               if key in state and key in current and key not in matched]
    if not dropped:
        return
    logger = logger or logging.getLogger("giga_exp")
    new_ps = list(model.patch_size)
    old_ps = metadata.get("patch_size") if isinstance(metadata, dict) else None
    if old_ps is not None:
        origin = f"checkpoint patch_size={list(old_ps)} → 当前 patch_size={new_ps}"
    else:
        # 旧格式 checkpoint 无 semantic metadata: 由 patch_in 输入维反推 patch volume
        weight = state.get("patch_in.weight")
        inferred = weight.shape[1] // model.in_channels if weight is not None and weight.ndim == 2 \
            and model.in_channels and weight.shape[1] % model.in_channels == 0 else None
        origin = (f"checkpoint 未记录 patch_size, 由 patch_in 输入维推断 patch volume={inferred} "
                  f"→ 当前 patch_size={new_ps}")
    message = (f"🚨 patchify 不兼容: {origin}。\n"
               f"    patchify 入口/出口层无法继承 (shape 不匹配): {', '.join(dropped)}, "
               f"共 {sum(state[k].numel() for k in dropped) / 1e6:.2f}M 参数保持重新随机初始化;\n"
               f"    其余 {len(matched)}/{len(state)} 项参数全部正常继承, step 按权重文件延续。\n"
               f"    patchify 层需要重新学习, 恢复初期 loss 会显著抬升, 属预期现象。")
    logger.warning(message.replace("\n", " "))
    print(f"\033[1;31m{message}\033[0m", flush=True)


def load_compatible_state_dict(model, state, metadata=None):
    """只加载名称和 shape 都匹配的参数，其余参数保留当前初始化值。

    AdaLN 结构自动迁移 (yaml model.adaln_type 注明目标结构):
    - basis 模型 + 旧 shared/dual 全秩 ckpt → apply_adaln_basis_migration 低秩转换后加载;
    - dual 模型 + 旧 shared ckpt → apply_mod_adaln_migration 拷贝初始化到双分支,
      step0 forward 与 shared AdaLN 完全等价, 无损热启动。

    patchify 兼容 (metadata 为 checkpoint semantic metadata, 可为 None):
    - ckpt 与模型 patch_size 一致 → 全量继承;
    - 模型 patchify、ckpt 未 patchify (patch_volume>1) → patch_in/out 权重复制扩展迁移;
    - ckpt 与模型 patch_size 不兼容 → patchify 入口/出口保持重新随机初始化 (红字警告),
      其余参数全部正常继承。"""
    if getattr(model, "is_mhc_model", False):
        from models.giga_transformer_mhc_transfer import load_mhc_compatible_state_dict
        counts = load_mhc_compatible_state_dict(model, state, metadata, allow_text_input_resize=True)
        logging.getLogger("giga_exp").info("mHC migration: %s", model.last_migration_report)
        return counts
    current = model.state_dict()
    basis = apply_adaln_basis_migration(current, state)
    if basis["source"] is None:
        # 模型不是 basis (shared/dual): 走原有 mod-adaln 拷贝迁移
        _report_mod_adaln_migration(apply_mod_adaln_migration(current, state))
    else:
        _report_adaln_basis_migration(basis)
    _report_text_trans_reinit(model, state)
    _report_image_pre_reinit(model, state)
    _report_moe_dense_upcycle(apply_dense_to_moe_migration(current, state))
    matched = {key: value for key, value in state.items()
               if key in current and current[key].shape == value.shape}
    patch_volume = math.prod(model.patch_size)
    if patch_volume > 1:
        for key in ("patch_in.weight", "out.weight", "out.bias"):
            if key not in state or key not in current or key in matched:
                continue
            value = state[key]
            if key == "patch_in.weight" and value.ndim == 2 and current[key].shape == (value.shape[0], value.shape[1] * patch_volume):
                matched[key] = value.repeat(1, patch_volume) / patch_volume
            elif key == "out.weight" and value.ndim == 2 and current[key].shape == (value.shape[0] * patch_volume, value.shape[1]):
                matched[key] = value.repeat(patch_volume, 1)
            elif key == "out.bias" and value.ndim == 1 and current[key].shape == (value.shape[0] * patch_volume,):
                matched[key] = value.repeat(patch_volume)
    _report_patchify_reinit(model, state, current, matched, metadata)
    result = model.load_state_dict(matched, strict=False)
    ignored = len(state) - len(matched)
    return len(matched), len(result.missing_keys), ignored


def checkpoint_distributed():
    return dist.is_available() and dist.is_initialized()


def load_weight_candidates(engine, directory=None, explicit_file=None, extra_directory=None):
    logger = logging.getLogger("giga_exp")
    distributed = checkpoint_distributed()
    if explicit_file is not None:
        candidates = [str(explicit_file)]
    else:
        candidates = []
        if not distributed or dist.get_rank() == 0:
            for folder in (directory, extra_directory):
                if folder is not None:
                    candidates.extend(str(p) for p in Path(folder).glob("step-*")
                                      if p.is_file() and re.fullmatch(r"step-\d+\.(safetensors|pt)", p.name))
            candidates.sort(key=lambda p: (int(Path(p).stem.split("-")[1]),
                                          Path(p).suffix == ".safetensors"), reverse=True)
    if distributed:
        objects = [candidates]
        dist.broadcast_object_list(objects, src=0)
        candidates = objects[0]
    for name in candidates:
        target, state, metadata, error = Path(name), None, None, None
        try:
            metadata = _read_checkpoint_metadata(target)
            int(metadata.get("samples_seen", 0))
            int(metadata.get("step", 0))
            if target.suffix == ".safetensors":
                from safetensors.torch import load_file
                state = load_file(str(target))
            else:
                state = torch.load(str(target), map_location="cpu", weights_only=True)
            if not isinstance(state, dict) or not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
                raise ValueError("Checkpoint is not a nonempty tensor state_dict")
        except Exception as exc:
            error = exc
            logger.warning("权重读取失败: %s (%s)", target, exc)
        failed = int(error is not None)
        if distributed:
            flag = torch.tensor([failed], device=engine.device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            failed = int(flag.item())
        if failed:
            del state
            if explicit_file is not None:
                raise RuntimeError(f"指定权重无法在所有 rank 加载: {target}") from error
            logger.warning("跳过不可读快照，所有 rank 一致回退到更早权重: %s", target)
            continue
        return target, state, metadata
    if candidates:
        raise RuntimeError(f"没有完整可读的权重快照: {directory}")
    return None, None, None


def load_pure_weights(engine, output_dir, checkpoint_path=None, fallback_path=None, *, strict_resume=False,
                      backup_dir=None):
    """Directory/auto resumes fall back together; an explicit weight file fails strictly."""
    source = Path(checkpoint_path).expanduser() if checkpoint_path else output_dir / "checkpoints" / "weights"
    explicit_file = source if checkpoint_path and not source.is_dir() else None
    extra = backup_dir / "checkpoints" / "weights" if backup_dir and not checkpoint_path else None
    target, state, metadata = load_weight_candidates(engine, directory=source, explicit_file=explicit_file,
                                                      extra_directory=extra)
    if target is None:
        if strict_resume:
            raise FileNotFoundError(f"state 恢复失败且没有纯权重，拒绝从零开始: {source}")
        if fallback_path is not None and checkpoint_path is None:
            return load_pure_weights(engine, output_dir, checkpoint_path=fallback_path)
        if checkpoint_path:
            raise FileNotFoundError(f"指定目录没有 step-* 权重文件: {source}")
        return 0
    step_match = re.search(r"step-(\d+)", target.name)
    step = int(step_match.group(1)) if step_match else int(metadata.get("step", 0))
    engine.giga_samples_seen = int(metadata.get("samples_seen", 0))
    engine.giga_data_cursor = metadata.get("data_cursor")
    engine.giga_resume_from_output = (target.parent.resolve() ==
                                      (Path(output_dir) / "checkpoints" / "weights").resolve()
                                      or (extra is not None and target.parent == extra))
    if step and "samples_seen" not in metadata and _dist_rank() == 0:
        logging.getLogger("giga_exp").warning("旧权重未保存 samples_seen; 样本计数从本次恢复起重新累计")
    semantic = metadata.get("giga_semantic_metadata")
    _warn_semantic_mismatch(engine.module, semantic, str(target))
    if strict_resume:
        error = None
        try:
            if step <= 0 or int(metadata.get("step", step)) != step:
                raise ValueError(f"纯权重 step 无效或与元数据不一致: {target}")
            engine.module.load_state_dict(state, strict=True)
            engine.optimizer.refresh_fp32_params()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        reason = _resume_error(error)
        if reason:
            raise RuntimeError(f"纯权重加载失败，拒绝继续训练: {target} ({reason})")
        matched, missing, unexpected = len(state), 0, 0
    elif hasattr(engine, "load_full_weights"):
        matched, missing, unexpected = engine.load_full_weights(state)
    else:
        matched, missing, unexpected = load_compatible_state_dict(engine.module, state, semantic)
        engine.optimizer.refresh_fp32_params()
    if _dist_rank() == 0:
        logging.getLogger("giga_exp").info("兼容恢复权重: %s, matched=%d, reinitialized=%d, ignored=%d", target, matched, missing, unexpected)
    return step


def _state_plan(checkpoint_dir, zero2, world):
    """Shared storage. Only rank 0 scans the ZeRO-2 DP shards."""
    from optimizations.checkpoint_storage import interrupted_publish
    tag = latest_state_tag(checkpoint_dir)
    if tag and interrupted_publish(checkpoint_dir, tag):
        tag = max((p.name for p in checkpoint_dir.glob("step-*")
                   if p.is_dir() and p.name[5:].isdigit() and not interrupted_publish(checkpoint_dir, p.name)),
                  key=lambda name: int(name[5:]), default=None)
    published=checkpoint_dir / "latest"
    if tag is not None and (not published.is_file() or published.read_text().strip()!=tag):
        raise ValueError("unpublished ZeRO state or stale latest pointer")
    if tag is None:
        raise FileNotFoundError(f"没有 state checkpoint: {checkpoint_dir}")
    if zero2:
        shards = set()
        for path in (checkpoint_dir / tag).glob("*zero_pp_rank_*_mp_rank_00_optim_states.pt"):
            match = re.fullmatch(r"(?:bf16_)?zero_pp_rank_(\d+)_mp_rank_00_optim_states.pt", path.name)
            if match and path.stat().st_size:
                shards.add(int(match[1]))
        if shards != set(range(world)):
            raise ValueError(f"{tag} ZeRO-2 optimizer 分片数={len(shards)}, 当前 world_size={world}, "
                             "卡数不匹配或分片不完整")
    return tag, _ckpt_dir_size_gib(checkpoint_dir / tag)


def _resume_error(error):
    """All ranks choose the same path before any EMA or weights collective."""
    if not checkpoint_distributed():
        return error
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    return next((f"rank {i}: {msg}" for i, msg in enumerate(errors) if msg), None)


def _resume_deepspeed(build_engine, output_dir, ema_options, logger, backup_dir=None):
    """Try full state first. A failed load may already have mutated ZeRO and LR state."""
    import gc

    rank, world = dist.get_rank(), dist.get_world_size()
    directory = output_dir / "checkpoints" / "state"
    bundle = build_engine()
    engine = bundle[0]
    plan = [None, None, None, directory]
    if rank == 0:
        try:
            zero2 = engine.zero_optimization_stage() == 2 and not engine.load_universal_checkpoint()
            choices = [directory]
            if backup_dir:
                choices.append(backup_dir / "checkpoints" / "state")
            for candidate in choices:
                try:
                    tag, size = _state_plan(candidate, zero2, world)
                except (OSError, ValueError) as exc:
                    if not isinstance(exc, FileNotFoundError):
                        logger.warning("state unavailable at %s: %s", candidate, exc)
                    plan[2] = plan[2] or str(exc)
                    continue
                if plan[0] is None or int(tag[5:]) > int(plan[0][5:]):
                    plan[0], plan[1], plan[3] = tag, size, candidate
            if plan[0]:
                plan[2] = None
                logger.info("CHECKPOINT_RESUME %s %s", plan[0], plan[3])
        except Exception as exc:
            plan[2] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(plan, src=0)
    tag, size, reason, directory = plan
    use_ema = ema_options.get("enabled", False)
    if use_ema:
        from optimizations.zero2_ema import Zero2EMA

    if tag is not None:
        error = ema = None
        try:
            hint = f"(checkpoint ≈{size:.0f} GiB, {world} rank 并行恢复，可能需 10~20 分钟)"
            with _loud_phase(rank, logger, f"🔄 恢复 DeepSpeed checkpoint {tag} (含 optimizer)", hint=hint):
                _, client = load_training_checkpoint(engine, directory, tag)
                step = int(client.get("step", tag.removeprefix("step-")))
                if step != int(tag.removeprefix("step-")):
                    raise ValueError(f"{tag} 与保存的 step={step} 不一致")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        reason = _resume_error(error)
        if not reason and use_ema:
            try:
                ema = Zero2EMA.create(engine, ema_options, step, directory / tag, client.get("zero2_ema"))
            except Exception as exc:
                error = f"EMA {type(exc).__name__}: {exc}"
            reason = _resume_error(error)
        if not reason:
            logger.info("🔁 已恢复完整 DeepSpeed checkpoint %s (含 optimizer), 从 step=%d 继续训练", tag, step)
            return bundle, step, ema

    raise RuntimeError(f"copy17 requires complete optimizer, EMA and cursor: {reason}")



def load_init_weights(model, init_path, strict=False):
    """SFT 初始化: 加载纯权重 (safetensors/pt) 到 model, 必须在 optimizer 创建前调用.

    init_path 可以是权重文件, 也可以是 checkpoints/weights 目录 (自动取最新 step-*)."""
    path = Path(init_path)
    if path.is_dir():
        candidates = sorted(path.glob("step-*.safetensors")) + sorted(path.glob("step-*.pt"))
        candidates = [p for p in candidates if p.is_file()]
        if not candidates:
            raise FileNotFoundError(f"init_from 目录没有权重文件: {path}")
        path = max(candidates, key=lambda p: int(p.name.split("-")[1].split(".")[0]))
    _warn_semantic_mismatch(model, _read_weight_metadata(path), str(path))
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path))
    else:
        state = torch.load(str(path), map_location="cpu")
    if getattr(model, "e_ref", None) is not None and strict:
        if "e_ref" not in state:
            state["e_ref"] = torch.zeros_like(model.e_ref, device="cpu")
        model.load_state_dict(state, strict=True)
        return path
    matched, missing, unexpected = load_compatible_state_dict(model, state, _read_weight_metadata(path))
    if strict and (missing or unexpected) and not getattr(model, "is_mhc_model", False):
        raise RuntimeError(f"init_from_strict: matched={matched}, missing={missing}, ignored={unexpected}")
    logging.getLogger("giga_exp").info("兼容初始化权重: %s, matched=%d, reinitialized=%d, ignored=%d", path, matched, missing, unexpected)
    return path


def wan_latent_stats(vae, device):
    """官方 Wan 约定 (diffusers WanPipeline): 模型侧 z_norm = (z_vae - mean) / std;
    decode 前 z_vae = z_norm * std + mean. Wan2.2 config 无 scaling_factor, 键为 z_dim/latents_mean/latents_std."""
    mean = torch.tensor(vae.config.latents_mean, device=device).view(1, vae.config.z_dim, 1, 1, 1).float()
    std_inv = (1.0 / torch.tensor(vae.config.latents_std, device=device)).view(1, vae.config.z_dim, 1, 1, 1).float()
    return mean, std_inv


SIGMA_BUCKETS = 10  # sigma 等宽分桶数: [0,0.1) ... [0.9,1.0]


def sigma_bucket_loss_stats(sigma, per_sample_loss):
    """按 sigma 等宽 10 桶汇总 per-sample loss, 跨卡 all_reduce 后返回 (各桶 loss 之和, 各桶样本数)."""
    with torch.no_grad():
        bins = (sigma.detach() * SIGMA_BUCKETS).long().clamp_(0, SIGMA_BUCKETS - 1)
        sums = torch.zeros(SIGMA_BUCKETS, device=sigma.device)
        sums.scatter_add_(0, bins, per_sample_loss.detach().float())
        counts = torch.bincount(bins, minlength=SIGMA_BUCKETS).float()
        stats = torch.stack([sums, counts])
    dist.all_reduce(stats)  # 20 个 float, 单次通信开销可忽略
    return stats[0], stats[1]


@torch.no_grad()
def _safe_log(tracker, run, payload, step, logger=None):
    """云端 tracker 单次 log 失败只降级告警, 不中断训练 (实验被删/网络抖动等)。"""
    if not run:
        return run
    try:
        tracker.log(payload, step=step)
    except Exception as exc:
        message = f"tracker log 失败, 本次跳过 (训练继续): {type(exc).__name__}"
        if logger is not None:
            logger.warning("⚠️ %s", message)
        else:
            print(f"⚠️ {message}", file=sys.stderr)
    return run


@torch.no_grad()
def run_next_batch_validation(engine, vae, tokenizer, text_encoder, device, dtype, batch, step, rank, cfg, output_dir, logger, wandb_run, swanlab_run=None,
                              group="next_batch", fixed_seed=None, case_id=None):
    """运行 flow ODE 验证，输出像素对比图和可追溯的 prompt 元数据。"""
    from PIL import Image, ImageDraw
    tc, val_cfg = cfg["components"]["text_encoder"], cfg["validation"]
    pixels = torch.from_numpy(batch["pixel_values"]).to(device) if "pixel_values" in batch else None
    prompts = [str(c).strip() or tokenizer.eos_token for c in batch["captions"]]
    negative_prompts = [tokenizer.eos_token] * len(prompts)
    prompts = chat_format_prompts(tokenizer, prompts, tc.get("use_chat_template"), tc.get("enable_thinking", True))
    negative_prompts = chat_format_prompts(tokenizer, negative_prompts, tc.get("use_chat_template"), tc.get("enable_thinking", True))
    inputs = tokenizer(prompts + negative_prompts, return_tensors="pt", padding=True, truncation=True, max_length=tc.get("max_length", 512)).to(device)
    text_all = encode_text(text_encoder, inputs, tc.get("layer"))
    mask_all = inputs.attention_mask.bool()
    text, neg = text_all[:len(prompts)], text_all[len(prompts):]
    mask, neg_mask = mask_all[:len(prompts)], mask_all[len(prompts):]
    frames = 1
    if pixels is not None:
        b, _, frames, h, w = pixels.shape
    else:
        b = len(batch["captions"])
        h, w = batch["image_size"]
    compress = vae.config.scale_factor_spatial
    mean, std_inv = wan_latent_stats(vae, device)
    ref_args = {}
    if "references" in batch:
        from data.datasets.reference_edit import encode_references
        refs = encode_references(vae, batch["references"], mean, std_inv, dtype)
        ref_args["reference_latents"] = [torch.cat((r, r), 0) for r in refs]
    noise_seed = int(fixed_seed) if fixed_seed is not None else int(val_cfg.get("seed", 42)) + step * 1000 + rank
    latent_frames = 1
    if frames > 1:
        stride = vae.config.scale_factor_temporal
        if (frames - 1) % stride:
            raise ValueError(f"Cannot reconstruct {frames} frames with temporal stride {stride}")
        latent_frames = (frames - 1) // stride + 1
        noise_seed = int(val_cfg.get("seed", 42))
    generator = torch.Generator(device=device).manual_seed(noise_seed)
    x = torch.randn(b, vae.config.z_dim, latent_frames, h // compress, w // compress, device=device, dtype=torch.float32, generator=generator)
    num_steps = int(val_cfg.get("num_inference_steps", 20))
    # σ schedule 与训练分布一致: u 线性 1→0 经 shift 变换 σ = s·u/(1+(s-1)·u), Euler 步长取相邻 σ 差
    shift = float(cfg["scheduler"].get("validation_shift") or cfg["scheduler"].get("shift") or 1.0)

    def shift_sigma(u):
        return shift * u / (1.0 + (shift - 1.0) * u)

    # MoE 统计收集 (full 档: 模态/去噪步用量/routing stability/expert RMS 全量指标, validation 出图用)
    module = engine.module
    collector = None
    moe_metrics_cfg = cfg.get("moe_metrics", {}) or {}
    if getattr(module, "moe_cfg", None) and moe_metrics_cfg.get("enabled", True):
        from models.moe_stats import MoEStatsCollector
        collector = MoEStatsCollector(mode=str(moe_metrics_cfg.get("validation_mode", "full")),
                                      top_k=int(module.moe_cfg.get("top_k", 2)),
                                      dead_expert_threshold=float(moe_metrics_cfg.get("dead_expert_threshold", 0.0)))
        module.set_moe_metrics_collector(collector)

    engine.eval()
    ode_error = None
    try:
        # 验证 batch 形状与训练不同, 会触发 Inductor 重编译; 其异步编译子进程一旦死亡,
        # 主进程会永久等待 (无任何报错, NCCL watchdog 也不管) —— 21:59 卡死即此因。
        # 注意 torch 2.10 的 compiler.disable 只支持装饰器用法: context manager 会在
        # __enter__ 直接 raise (曾导致 36000/37000/38000 验证全部静默跳过)。故在循环外
        # 把 engine 包成禁编译版本, ODE 循环全程 eager。
        # Fixed cases are sharded across ranks; replicated ZeRO-0/1/2 weights need no engine collectives.
        eager_engine = torch.compiler.disable(module if group == "fixed" else engine)
        for i in range(num_steps):  # σ: 1(噪声) → 0(数据), v = noise - data
            if collector is not None:
                # ODE 步序号 (0..N-1): collector 用它统计去噪步用量 + 相邻步 routing stability
                module.set_moe_denoising_step(i)
            sigma = shift_sigma(1.0 - i / num_steps)
            next_sigma = shift_sigma(1.0 - (i + 1) / num_steps)
            model_input = x.to(dtype)
            timestep = torch.full((b,), sigma * 1000.0, device=device)
            v_all = eager_engine(
                torch.cat((model_input, model_input), 0),
                torch.cat((timestep, timestep), 0),
                torch.cat((neg, text), 0),
                torch.cat((neg_mask, mask), 0), **ref_args,
            ).float()
            v_uncond, v_cond = v_all.chunk(2, 0)
            guidance_scale = float(val_cfg.get("guidance_scale", 3.0))
            v = v_uncond + guidance_scale * (v_cond - v_uncond)
            x = x - v * (sigma - next_sigma)
    except Exception as exc:
        # 捕获而非直接抛出: reduce_collector 是集合通信, 所有 rank 必须到达, 否则死锁;
        # 统计汇总完再原样抛出 (调用方按既有逻辑跳过本步验证)
        ode_error = exc
        logger.warning("⚠️ step=%d rank=%d ODE 推理异常 (MoE 统计汇总后再抛出): %s", step, rank, repr(exc))
    finally:
        engine.train()
        module.set_moe_metrics_collector(None)
        module.set_moe_denoising_step(None)

    if collector is not None:
        try:
            from models.moe_stats import reduce_collector
            # ZeRO-1 数据并行: 各 rank 看到不同 token, WORLD 组求和后再算比率
            reduce_collector(collector)
            if rank == 0:
                summary = collector.summary()
                summary["step"] = step
                moe_dir = output_dir / "validation" / f"step-{step:08d}" / "moe_metrics"
                moe_dir.mkdir(parents=True, exist_ok=True)
                (moe_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
                from models.moe_visualization import plot_all, plot_checkpoint_trends
                plot_all(summary, moe_dir)
                plot_checkpoint_trends(output_dir / "validation", moe_dir / "checkpoint_trends")
                logger.info("📊 step=%d MoE validation 图表 → %s", step, moe_dir)
                if swanlab_run:
                    payload = {f"val_moe/{png.stem}": swanlab.Image(str(png)) for png in sorted(moe_dir.glob("*.png"))}
                    if payload:
                        _safe_log(swanlab, swanlab_run, payload, step, logger)
        except Exception as exc:
            logger.warning("⚠️ step=%d MoE 统计/绘图失败 (训练继续): %s", step, repr(exc))
    if ode_error is not None:
        raise ode_error
    gen = vae.decode((x / std_inv + mean).to(vae.dtype)).sample

    def to_uint8(t):  # [C,T,H,W] → HWC uint8
        frame = t[:, 0].float().clamp(-1, 1).permute(1, 2, 0).cpu().numpy()
        return ((frame + 1) * 127.5).round().astype("uint8")

    label_h, gap = (20 if pixels is not None else 0), 8
    black = (0, 0, 0)
    rows = []
    for i in range(min(b, 8)):
        src = to_uint8(pixels[i]) if pixels is not None else None
        out = to_uint8(gen[i])
        row = Image.new("RGB", (w * 2 + gap if src is not None else w, label_h + h), black)
        if src is not None:
            draw = ImageDraw.Draw(row)
            ref_label = "TARGET" if "references" in batch else "INPUT"
            draw.text((4, 3), f"{i + 1}. {ref_label}", fill=(225, 225, 225))
            draw.text((w + gap + 4, 3), f"{i + 1}. GEN", fill=(225, 225, 225))
            row.paste(Image.fromarray(src), (0, label_h))
        gen_left = w + gap if src is not None else 0
        row.paste(Image.fromarray(out), (gen_left, label_h))
        if batch.get("references"):
            from PIL import ImageOps
            prefix_width = len(batch["references"]) * (w + gap)
            comparison = Image.new("RGB", (prefix_width + row.width, row.height), black)
            comparison.paste(row, (prefix_width, 0))
            draw = ImageDraw.Draw(comparison)
            for j, reference in enumerate(batch["references"]):
                ref = Image.fromarray(to_uint8(torch.as_tensor(reference["pixels"][i])))
                ref = ImageOps.contain(ref, (w, h))
                left = j * (w + gap)
                comparison.paste(ref, (left + (w - ref.width)//2, label_h + (h - ref.height)//2))
                draw.text((left + 4, 3), f"REF {j + 1}", fill=(225, 225, 225))
            row = comparison
        rows.append(row)
    grid = Image.new("RGB", (rows[0].width, sum(r.height + 4 for r in rows) - 4), black)
    y = 0
    grid_row_offsets = []
    for r in rows:
        grid.paste(r, (0, y))
        grid_row_offsets.append(y + label_h)
        y += r.height + 4
    val_dir = output_dir / ("validation_fixed" if group == "fixed" else "validation") / f"step-{step:08d}"
    val_dir.mkdir(parents=True, exist_ok=True)
    stem = case_id if case_id is not None else f"rank{rank}"
    atomic_write(val_dir / f"{stem}.png", lambda p: grid.save(p, format="PNG"))
    info = {  # 验证信息落盘 JSON, 便于追溯每个样本的生成条件
        "step": step,
        "rank": rank,
        "seed": noise_seed,
        "group": group,
        "case_id": case_id,
        "raw_prompts": list(batch["captions"]),
        "num_inference_steps": num_steps,
        "guidance_scale": float(val_cfg.get("guidance_scale", 3.0)),
        "validation_shift": shift,
        "pixel_size": [h, w],
        "latent_size": [h // compress, w // compress],
        "negative_prompt": tokenizer.eos_token,
        "prompts": prompts,
        "grid_image": f"{stem}.png",
        "grid_row_offsets": grid_row_offsets,
    }
    if "references" in batch:
        info["grid_width"] = grid.width
        info["samples"] = batch["sample_metadata"]
        info["reference_previews"] = []
        for slot, reference in enumerate(batch["references"], 1):
            name = f"{stem}-ref-{slot}.png"
            ref_image = Image.fromarray(to_uint8(torch.as_tensor(reference["pixels"][0])))
            atomic_write(val_dir / name, lambda path: ref_image.save(path, format="PNG"))
            info["reference_previews"].append(name)
    if frames > 1:
        from data.datasets.panda_video_overfit import write_comparison
        fps = cfg["dataset"]["fps"]
        videos = []
        for i, meta in enumerate(batch["sample_metadata"]):
            name = f"{stem}-sample-{meta['sample_id']}.mp4"
            atomic_write(val_dir / name, lambda p: write_comparison(p, pixels[i], gen[i], fps))
            videos.append(name)
        info.update(videos=videos, fps=fps, num_frames=frames, latent_frames=latent_frames)
    atomic_write(val_dir / f"{stem}.json",
                 lambda p: p.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"))
    logger.info("🖼️ step=%d rank=%d %s 推理完成: %d samples → %s", step, rank,
                "next-batch" if group == "next_batch" else group, b, val_dir / f"{stem}.png")
    if rank == 0 and (wandb_run or swanlab_run):
        caption = "\n".join(f"{i}. {prompt}" for i, prompt in enumerate(info["raw_prompts"][:8], 1))
        for tracker, run in ((wandb, wandb_run), (swanlab, swanlab_run)):
            if run:
                _safe_log(tracker, run, {"val/grid": tracker.Image(grid, caption=caption)}, step, logger)


def fixed_validation_plan(cfg):
    fixed = cfg.get("validation", {}).get("fixed", {})
    if not fixed.get("enabled", False):
        return []
    if int(fixed.get("every_n_steps", cfg["validation"].get("every_n_steps", 1000))) <= 0:
        raise ValueError("Fixed validation interval must be positive")
    size = fixed.get("image_size", [512, 512])
    if len(size) != 2 or any(int(v) <= 0 or int(v) % 16 for v in size):
        raise ValueError("validation.fixed.image_size must contain two positive multiples of 16")
    plan, names = [], set()
    for i, item in enumerate(fixed.get("prompts", [])):
        name = str(item.get("id", f"case-{i:02d}"))
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in names:
            raise ValueError(f"Invalid or duplicate fixed validation id: {name}")
        prompt = str(item["prompt"]).strip()
        if not prompt:
            raise ValueError(f"Empty fixed prompt: {name}")
        names.add(name)
        plan.append(dict(id=name, category=item.get("category", "other"), prompt=prompt,
                         seed=int(item.get("seed", int(fixed.get("seed", 42)) + i)),
                         image_size=list(map(int, size))))
    for item in fixed.get("edit_cases", []):
        name = item["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in names:
            raise ValueError(f"Invalid or duplicate fixed validation id: {name}")
        if (not re.fullmatch(r"[A-Za-z0-9_-]+", item["source"])
                or Path(item["shard"]).name != item["shard"] or not item["shard"].endswith(".parquet")
                or type(item["row"]) is not int or item["row"] < 0
                or not str(item["sample_id"]).strip() or not item["prompt"].strip()):
            raise ValueError(f"Invalid validation.fixed.edit_cases entry: {name}")
        names.add(name)
        plan.append(dict(item, category="edit", seed=int(item.get("seed", fixed.get("seed", 42)))))
    if not plan:
        raise ValueError("Fixed validation enabled without prompts or edit cases")
    return plan


def run_fixed_validation(engine, vae, tokenizer, text_encoder, device, dtype, step, rank, cfg, output_dir, logger, wandb_run, swanlab_run=None):
    if engine.zero_optimization_stage() >= 3:
        raise ValueError("Sharded fixed validation requires replicated model weights (ZeRO-0/1/2)")
    plan = fixed_validation_plan(cfg)
    world = dist.get_world_size() if checkpoint_distributed() else 1
    fixed_cfg = dict(cfg, moe_metrics={"enabled": False})
    for i, case in enumerate(plan):
        if i % world != rank:
            continue
        try:
            if "shard" in case:
                from data.datasets.reference_edit import fixed_edit_batch
                batch = fixed_edit_batch(cfg, case)
            else:
                batch = {"captions": [case["prompt"]], "image_size": case["image_size"]}
            run_next_batch_validation(engine, vae, tokenizer, text_encoder, device, dtype,
                                      batch, step, rank, fixed_cfg, output_dir, logger, None,
                                      group="fixed", fixed_seed=case["seed"], case_id=case["id"])
        except Exception:
            logger.exception("固定验证失败: step=%d case=%s", step, case["id"])
            torch.cuda.empty_cache()
    if checkpoint_distributed():
        dist.barrier()
    if rank == 0:
        from optimizations.validation_preview import log_validation_preview

        val_dir = output_dir / "validation_fixed" / f"step-{step:08d}"
        try:
            val_dir.mkdir(parents=True, exist_ok=True)
            atomic_write(val_dir / "cases.json",
                         lambda p: p.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"))
            log_validation_preview(val_dir, logger)
        except OSError:
            if not cfg.get("training", {}).get("checkpoint_fallback_root"):
                raise
            logger.exception("无法保存验证预览，继续执行 checkpoint")
            return
        for tracker, run in ((wandb, wandb_run), (swanlab, swanlab_run)):
            if run:
                payload = {f"val_fixed/{case['id']}": tracker.Image(
                               str(val_dir / f"{case['id']}.png"), caption=case["prompt"])
                           for case in plan if (val_dir / f"{case['id']}.png").is_file()}
                if payload:
                    _safe_log(tracker, run, payload, step, logger)


def print_banner(cfg, rank):
    if rank != 0:
        return
    red, reset = "\033[1;31m", "\033[0m"
    model = cfg["model"]
    fa3_file = THIRDPARTY / "flash_attn_interface.py"
    fa3_state = "READY ✅" if fa3_file.exists() else "MISSING ❌"
    print(f"{red}{'=' * 74}{reset}", flush=True)
    print(f"{red}⚠️  ATTENTION BACKEND: FlashAttention 3 (fa3) [{fa3_state}]{reset}", flush=True)
    print(f"{red}    copied from /home/jovyan/pfs/users/zhanqian.wu/thirdparty → {THIRDPARTY}{reset}", flush=True)
    print(f"{red}{'=' * 74}{reset}", flush=True)
    print(f"🧠 Giga-Exp stage_1 | flow matching (T={cfg['dataset'].get('num_frames', 1)})", flush=True)
    print(f"📐 DiT: dim={model['dim']} layers={model['layers']} heads={model['heads']} ffn={model['ffn_dim']} head_dim={model['dim'] // model['heads']}", flush=True)
    atype = model.get("adaln_type") or ("dual" if model.get("mod_adaln") else "shared")
    arank = model.get("adaln_rank", 64)
    adaln_desc = {"shared": "shared (每层全序列一个 mod)",
                  "dual": "dual-branch (mod_img/mod_txt 全秩, MiniMax H3 风格)",
                  "basis": f"basis r={arank} (共享基 adaln_basis + 每层双分支系数头)"}[atype]
    print(f"🎚️  AdaLN: {adaln_desc}", flush=True)
    tt = model.get("text_trans")
    if isinstance(tt, dict) and tt.get("enabled", True):
        tt_desc = f"ON (layers={tt.get('layers', 2)}, heads={tt.get('heads', model['heads'])}, 恒等零初始化热启动)"
    elif tt:
        tt_desc = f"ON (layers=2, heads={model['heads']}, 恒等零初始化热启动)"
    else:
        tt_desc = "off (文本 token 直进主 DiT)"
    print(f"✍️  Text Refiner(text_trans): {tt_desc}", flush=True)
    moe_desc = model.get("moe")
    if moe_desc:
        print(f"🧩 MoE FFN: experts={moe_desc.get('num_experts', 4)} top-k={moe_desc.get('top_k', 2)} (每 expert ffn_dim={model['ffn_dim']}) | "
              f"router fp32 | phase A 强制均衡 0~{moe_desc.get('phase_a_steps', 500)} → B 渐进 →{moe_desc.get('phase_b_end_step', 2000)} | "
              f"load_balance={moe_desc.get('load_balancing_weight', 0.01)} z_loss={moe_desc.get('router_z_loss_weight', 0.001)}", flush=True)
    print(f"⚡ 加速: torch.compile={'ON (dynamic)' if cfg['training'].get('torch_compile') else 'off'} | FA3={'READY (varlen 支持右 padding)' if _giga_transformer._FA3 else 'MISSING (SDPA 回退)'}", flush=True)
    print(f"🌀 RoPE: axes(t/h/w)={model['rope_axes_dims']} theta={model['rope_theta']} — time axis retained for video", flush=True)
    print(f"📝 Text encoder: {cfg['components']['text_encoder']['pretrained_path']}", flush=True)
    print(f"🎞️  VAE: {cfg['components']['wan_vae']['pretrained_path']} (48ch)", flush=True)
    print(f"🗃️  Dataset: {cfg['dataset']['database_path']}", flush=True)
    if cfg["dataset"].get("dataset_type") == "panda_video_overfit":
        ds = cfg["dataset"]
        print(f"    {len(ds['clips'])} clips | {ds['size_wh']} | {ds['fps']} fps", flush=True)
    else:
        print(f"    sources={len(cfg['dataset']['image_sources'])} | buckets={cfg['dataset']['buckets']} | long_edge={cfg['dataset']['long_edge']}", flush=True)
        print(f"    edit_training={cfg['dataset']['edit_training_enabled']} | index_cache={'output/dataset_index_cache (复用)' if not cfg['dataset'].get('refresh_index_cache') else '强制重建'}", flush=True)
    print(f"🎚️  Scheduler: {cfg['scheduler']['type']} shift={cfg['scheduler']['shift']} | valid_shift={cfg['scheduler'].get('validation_shift')}", flush=True)
    print(f"⚙️  Optimizer: {cfg['training']['optimizer']} | lr={cfg['training']['learning_rate']} | warmup={cfg['training'].get('lr_warmup_steps')} | max_epochs={cfg['training']['max_epochs']} | cosine", flush=True)
    print(f"    global_batch={cfg['fast_185']['request_images_per_rank']}×{cfg['distributed'].get('world_size', '?')} GPUs | precision={cfg['training'].get('mixed_precision')}", flush=True)
    print(f"💾 Output: {cfg['output_dir']}", flush=True)
    print(f"📊 Wandb: project={cfg['logging']['wandb']['project']} name={cfg['logging']['wandb']['name']} enabled={cfg['logging']['wandb'].get('enabled')}", flush=True)
    sl = cfg["logging"].get("swanlab", {})
    if sl.get("enabled"):
        print(f"📊 SwanLab: project={sl['project']} name={sl['name']}", flush=True)
    if cfg["training"].get("regional_compile", False):
        print("⚡ DiT regional compile: norm/modulation, FFN, residual; guard misses use eager", flush=True)


def main(cleanup):
    global _startup
    cfg, swanlab_key = _startup
    del _startup
    torch.set_float32_matmul_precision("high")
    sigma_sampler = TrainingSigmaSampler(cfg["scheduler"])
    from optimizations.training_gc import TrainingGC
    gc_policy = TrainingGC(cfg["training"].get("manual_gc_interval", 0))
    cleanup.callback(gc_policy.close)
    from optimizations.data_cursor_start import parse_data_cursor_start
    parse_data_cursor_start(cfg["training"].get("data_cursor_start", "auto"))
    training = cfg["training"]
    if (training.get("resume_mode") != "state" or training.get("init_from") is not None
            or training.get("initial_resume_from") is not None or not training.get("resume_optimizer")
            or not training.get("resume_lr_scheduler") or training.get("bos_resume_policy") != "strict"
            or training.get("mixed_precision") != "bf16" or not cfg.get("ema", {}).get("enabled")):
        raise ValueError("copy17 requires strict BF16 state resume")
    for key in ("overlap_second_micro_cpu_plan", "async_snapshot_export"):
        if type(training.get(key, False)) is not bool:
            raise ValueError(f"{key} must be boolean")
    sl = cfg["logging"]["swanlab"]
    if "api_key" in sl or sl.get("new_run_on_restart"):
        raise ValueError("copy17 requires sanitized SwanLab configuration and original run")
    fixed_validation_plan(cfg)
    # distributed.timeout_seconds 应用到 default PG (原裸调用用 torch/DS 默认 1800s,
    # yaml 里的 7200s 从未生效; 2026-11-19 数据挂起事故里 watchdog 提前到 30min 团灭)
    _pg_timeout = datetime.timedelta(seconds=int(cfg.get("distributed", {}).get("timeout_seconds", 1800)))
    validate_backend(cfg)
    cfg.setdefault("distributed", {})
    selected_backend = backend_name(cfg)
    ema_options = cfg.get("ema", {})
    if ema_options.get("enabled", False) and selected_backend != "deepspeed":
        raise ValueError("ema.enabled requires DeepSpeed ZeRO-2")
    # Direct torchrun invocations may bypass the shell preflight.
    connections = cfg["distributed"].get("cuda_device_max_connections")
    if connections is not None:
        if type(connections) is not int or not 1 <= connections <= 32:
            raise ValueError("cuda_device_max_connections must be an integer in [1, 32]")
        os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = str(connections)
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if selected_backend == "deepspeed":
        import deepspeed
        deepspeed.init_distributed(timeout=_pg_timeout)
    else:
        dist.init_process_group("nccl", timeout=_pg_timeout)
    rank = dist.get_rank()
    cfg["distributed"]["world_size"] = dist.get_world_size()
    print_banner(cfg, rank)
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    output_dir = Path(cfg["output_dir"])
    logger = setup_logging(output_dir, rank)
    try:
        import slow16
        slow16.start_health(cleanup, os.environ["GIGA_RUN_LOG_DIR"], rank,
                            lambda: step, lambda: data_stream, lambda: fast.diag)
    except Exception:
        pass
    from optimizations.data_step_info import (
        DataStepInfo, data_console_color, data_supply_metrics, format_data_panel, log_training_step,
    )

    console_color = data_console_color(sys.stderr)

    def display_step_panel(panel):
        tqdm.write(panel, file=sys.stderr)

    data_step_info = DataStepInfo(
        cfg.get('dataset', {}).get('bos_dataset', {}) or {}, rank, logger, None, device=device,
    )
    if rank == 0:
        logger.info("distributed world_size=%s node_rank=%s global_rank=%s local_rank=%s", os.environ.get("WORLD_SIZE", "1"), os.environ.get("GIGA_NODE_RANK", os.environ.get("NODE_RANK", "0")), os.environ.get("RANK", "0"), os.environ.get("LOCAL_RANK", "0"))
    checkpoint_dir = output_dir / "checkpoints" / "state"
    from optimizations.checkpoint_storage import fallback_directory
    backup_dir = fallback_directory(output_dir, cfg["training"])
    if backup_dir is None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    elif selected_backend != "deepspeed":
        raise ValueError("checkpoint_fallback_root requires DeepSpeed")
    elif rank == 0:
        logger.info("Checkpoint primary=%s fallback=%s", output_dir, backup_dir)

    tc, dc = cfg["components"]["text_encoder"], cfg["components"]["wan_vae"]
    dtype = torch.bfloat16 if cfg["training"].get("mixed_precision", "bf16") == "bf16" else torch.float16
    tokenizer = build_tokenizer(tc)
    if len(tokenizer) <= 1:
        raise ValueError(f"tokenizer 词表异常: {tc['tokenizer_path']}")
    with _loud_phase(rank, logger, f"🧮 加载文本编码器 ({_load_size_gib(tc['pretrained_path']):.1f} GiB): {tc['pretrained_path']}",
                     hint="(safetensors 分片读取 + 权重上卡)", every_s=30):
        text_encoder = build_text_encoder(tc, dtype, device)
    # VAE bf16 推理: encode 每 micro step 都跑, fp32 全程无必要; 归一化 mean/std 仍 fp32,
    # sample bf16 → 减 fp32 mean 自动升回 fp32, 下游 latents/xt 精度不变
    vae_dir = Path(dc["pretrained_path"]) / dc.get("subfolder", "vae")
    with _loud_phase(rank, logger, f"🎞️ 加载 VAE ({_load_size_gib(vae_dir):.1f} GiB): {vae_dir}",
                     hint="(单文件 safetensors 读取 + 上卡)", every_s=30):
        vae = AutoencoderKLWan.from_pretrained(dc["pretrained_path"], subfolder=dc.get("subfolder", "vae"), torch_dtype=torch.bfloat16, local_files_only=True).eval().to(device)
    latents_mean, latents_std_inv = wan_latent_stats(vae, device)
    for parameter in (*text_encoder.parameters(), *vae.parameters()):
        parameter.requires_grad_(False)

    regional_compile_requested = bool(cfg["training"].get("regional_compile", False))

    def build_engine():
        # model.type 分发 (缺省 giga = GigaExpTransformer): wan5b_ss 为 Wan2.2 5B 单流化结构
        model = build_diffusion_model(cfg).to(device, dtype=dtype)
        if rank == 0 and getattr(model, "fused_ops", False):
            logger.info("Packed DiT configured fused_ops=true (BF16 Triton RoPE, AdaLN affine, gated residual, native RMSNorm)")
        model.giga_text_encoder_metadata = text_encoder_metadata(tc)
        if getattr(model, "has_moe", False):
            # router 要求全 fp32: .to(bf16) 会把 gate 一并降精度, 这里回浮 (权重常驻 fp32)
            model.cast_router_fp32()
            if rank == 0:
                logger.info("MoE router gate 已回浮 fp32 (模型其余参数 bf16)")
        if regional_compile_requested and cfg["training"].get("torch_compile"):
            raise ValueError("regional_compile and whole-model torch_compile are mutually exclusive")
        if cfg["training"].get("torch_compile"):
            # nn.Module.compile 就地编译: 参数名/state_dict 结构不变, 与 DeepSpeed/优化器分组/断点恢复兼容。
            # 注意: 此处不能写 "import torch._dynamo" —— 函数内 import torch.* 会把 torch 绑定为 main 的局部变量,
            # 导致更早执行的 torch.device(...) 抛 UnboundLocalError; from-import 只绑定 dynamo_config, 无此问题。
            from torch._dynamo import config as dynamo_config
            dynamo_config.cache_size_limit = 64  # text 长度动态变化, 放宽 guard 缓存避免反复重编译
            # 输入所有维度默认按 dynamic 编译, 从源头消除"新 shape → 中途重编译"风暴:
            # 单 rank 重编译时其余 rank 会在梯度 allreduce 上干等数分钟, 表现为整卡集体假死。
            dynamo_config.assume_static_by_default = False
            # 关闭 duck shaping (2026-11-19 48卡实测): 首次编译 H==W 时 dynamo 把两个空间维合并
            # 成同一符号并加 x.size()[3]==x.size()[4] 守卫, 换矩形桶 (512x384/384x512/256x192 等)
            # 即守卫失败整图重编译。关闭后 H/W 始终独立符号, 桶间零重编译。
            from torch.fx.experimental import _config as fx_config
            fx_config.use_duck_shape = False
            model.compile(dynamic=True)
            if rank == 0:
                _blue_print("⚡ torch.compile 已启用 (dynamic=True): 前几步为编译 warmup, step 耗时会先长后短, 属正常现象")
                logging.getLogger("giga_exp").info("torch.compile enabled (dynamic=True), first steps are compile warmup")
        if selected_backend == "deepspeed":
            client_optimizer = build_optimizer(model, cfg["training"])
            ds_config = build_deepspeed_config(cfg, dist.get_world_size())
            with _loud_phase(rank, logger, f"⚙️ DeepSpeed 引擎初始化 (world_size={dist.get_world_size()}, ZeRO 权重分片)",
                             hint="(静默数分钟属正常)"):
                engine, ds_optimizer, _, _ = deepspeed.initialize(
                    model=model, model_parameters=model.parameters(), optimizer=client_optimizer,
                    config=ds_config,
                )
        else:
            engine = FSDP2Engine(model, cfg, dtype)
            client_optimizer = ds_optimizer = engine.optimizer
            ds_config = {"gradient_clipping": engine.gradient_clipping}
        logger.info("training backend=%s world_size=%d CUDA_DEVICE_MAX_CONNECTIONS=%s "
                    "reduce_scatter=%s postscale_gradients=%s", selected_backend, dist.get_world_size(),
                    os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS"), getattr(ds_optimizer, "reduce_scatter", None),
                    getattr(ds_optimizer, "postscale_gradients", None))
        return engine, client_optimizer, ds_optimizer, ds_config

    if selected_backend != "deepspeed" or dist.get_world_size() != 256:
        raise RuntimeError("copy17 requires DeepSpeed on 256 ranks")
    bundle, step, ema = _resume_deepspeed(build_engine, output_dir, ema_options, logger, backup_dir)
    engine, client_optimizer, ds_optimizer, ds_config = bundle
    if (step < 10000 or step % 2000 or ema is None or ema.updates != step or
            engine.global_steps != step or engine.giga_samples_seen != step * 1024):
        raise RuntimeError("copy17 requires the complete 256-rank checkpoint")
    dist.barrier()

    exports = None
    if cfg["training"].get("async_snapshot_export") is True:
        from optimizations.snapshot_export import ExportQueue
        from optimizations.checkpoint_storage import collective
        if backup_dir is None or ema is None or selected_backend != "deepspeed":
            raise ValueError("async_snapshot_export requires staged ZeRO-2 EMA checkpoints")
        exports = engine._snapshot_exports = ExportQueue(output_dir, backup_dir)
        if rank == 0:
            cleanup.callback(exports.wait)
        collective(lambda: exports.launch() if rank == 0 else None)

    with _loud_phase(rank, logger, "📦 数据集索引加载",
                     hint="(mmap 列式索引: rank0 构建/加载, 其余 rank 只读映射共享; 首次构建约数分钟, 命中缓存秒级)"):
        if cfg["dataset"].get("dataset_type") == "panda_video_overfit":
            from data.datasets.panda_video_overfit import PandaVideoOverfitDataset
            data = PandaVideoOverfitDataset(cfg["dataset"])
        else:
            image_cfg = cfg["dataset"]
            if image_cfg.get("task_sample_weights"):
                if not (image_cfg.get("edit_training_enabled") and cfg["model"].get("reference_conditioning")):
                    raise ValueError("Mixed training requires edit_training_enabled and reference_conditioning")
                # The original PFS/BOS stream owns only T2I records and its exact cursor.
                image_cfg = dict(image_cfg, edit_training_enabled=False, edit_database_path=None, edit_sources=[])
            data = GigaLMDBDataset(image_cfg, seed=int(cfg.get("seed", 42)), index_cache_dir=str(output_dir / "dataset_index_cache"))
    if rank == 0:
        _blue_print(f"📦 dataset ready: records={len(data.records)}")
        logger.info("dataset ready: records=%d buckets=%s", len(data.records), {key: len(value) for key, value in data.bucket_indices.items()})
    from runtime185 import Policy, subset
    # One tagged request is a full local update. Microbatching happens after admission.
    request_size = cfg["fast_185"]["request_images_per_rank"]
    # Locality policy is restored below before constructing worker iterators.
    _sort_keys = getattr(getattr(data, "records", None), "read_keys", None)
    sampler_kwargs = dict(batch_size=request_size, weights=cfg["dataset"]["bucket_sampling_weights"], bucket_batch_sizes=dict.fromkeys(cfg["dataset"]["buckets"], request_size), seed=int(cfg.get("seed", 42)), rank=rank, world_size=dist.get_world_size(), randomize_order_on_start=True, drop_last=True, sort_keys_fn=_sort_keys)
    bos_options = getattr(data, "bos_config", {}).get("async_prefetch", {})
    if bos_options.get("enabled", False) and bos_options.get("mode", "pfs_backed") == "pfs_backed":
        from optimizations.opportunistic_bos import IndependentQuotaSampler
        batch_sampler = IndependentQuotaSampler(data, int(cfg["training"]["max_epochs"]), **sampler_kwargs)
        logger.info("PFS-backed optional BOS budget: %s", batch_sampler.optional_bos_policy)
    else:
        from cached185 import CachedSampler
        batch_sampler = CachedSampler(data.bucket_indices, plan=cfg["fast_185"]["plan"], **sampler_kwargs)
        if rank == 0:
            logger.info("185 cached plan %s updates=%d quotas=%s",batch_sampler.plan_id,len(batch_sampler),batch_sampler.quotas)
    if getattr(data, "bos_config", None) is not None:
        batch_sampler.bos_index_fingerprint = data.index_fingerprint
    steps_per_epoch = len(batch_sampler)
    if steps_per_epoch <= 0:
        raise ValueError("数据集没有可训练的完整 batch")
    max_epochs = int(cfg["training"]["max_epochs"])
    if max_epochs <= 0:
        raise ValueError("max_epochs 必须为正整数")
    grad_accum = 1  # requests per update for epoch budget and exact resume
    if grad_accum <= 0:
        raise ValueError("gradient_accumulation_steps 必须为正整数")
    from optimizations.data_cursor_start import configure_data_cursor_start, dataset_max_steps, stamp_data_origin
    data_origin_step = configure_data_cursor_start(engine, cfg["training"], step)
    max_steps = dataset_max_steps(steps_per_epoch, max_epochs, grad_accum, data_origin_step)
    mix = None
    if cfg["dataset"].get("task_sample_weights"):
        from data.datasets.reference_edit import build_manifest, EditRows, ReferenceMix
        ds = cfg["dataset"]
        manifest = [None, None]
        if rank == 0:
            try:
                manifest[0] = str(build_manifest(ds))
            except Exception as exc:
                manifest[1] = repr(exc)
        dist.broadcast_object_list(manifest, src=0)
        if manifest[1]:
            raise RuntimeError(f"Edit index build failed: {manifest[1]}")
        grid = 16 * math.lcm(*cfg["model"]["patch_size"][1:])
        rows = EditRows(ds, manifest[0], int(cfg.get("seed", 42)), grid,
                        heldout=cfg["validation"].get("fixed", {}).get("edit_cases", ()))
        saved = (getattr(engine, "giga_data_cursor", None) or {}).get("reference_mix")
        mix = ReferenceMix(ds, rows, saved, step)
        t2i_batch_sizes = set(ds.get("bucket_batch_sizes", {}).get(k, cfg["training"]["batch_size_per_device"]) for k in ds["buckets"])
        # The base plan counts T2I requests. Budget the additional one-example edit requests.
        expected_batch = max(t2i_batch_sizes)
        max_steps = math.ceil(max_steps * (1 + expected_batch * mix.fraction / (1 - mix.fraction)))
        logger.info("Edit rows=%d, target edit fraction=%.3f", rows.ends[-1], mix.fraction)
    logger.info("Data cursor start=%s dataset_origin_step=%d global_step=%d remaining_updates=%d",
                cfg["training"].get("data_cursor_start", "auto"), data_origin_step, step, max_steps - step)
    cfg["training"]["total_steps"] = max_steps
    if cfg["training"].get("lr_follow_data_cursor", False):
        cfg["training"]["_lr_origin_step"] = data_origin_step
        logger.info("LR data origin=%d schedule_steps=%d", data_origin_step, max_steps - data_origin_step)
    if step > max_steps:
        raise ValueError(f"恢复 step={step} 超过 {max_epochs} epoch 的总步数 {max_steps}")
    engine.giga_ready_pipeline_enabled = bool(cfg["training"].get("ready_data_pipeline", False))
    locality_cfg = cfg["dataset"].get("tar_locality", {})
    locality_enabled = bool(locality_cfg.get("enabled", False))
    from optimizations.tar_locality_state import saved_tar_order, locality_activation
    saved_order = saved_tar_order(getattr(engine, "giga_data_cursor", None))
    if saved_order is not None and not locality_enabled:
        raise ValueError("Checkpoint uses TAR locality; keep dataset.tar_locality.enabled=true to resume exactly")
    if locality_enabled:
        if not engine.giga_ready_pipeline_enabled or _sort_keys is None:
            raise ValueError("TAR locality requires ready_data_pipeline and columnar TAR indices")
        if saved_order is not None:
            if int(saved_order["block_samples"]) != int(locality_cfg.get("block_samples", 128)):
                raise ValueError("Do not change TAR locality block_samples while resuming an existing order")
            batch_sampler.configure_tar_locality(saved_order, read_columns_fn=data.records.read_columns)
    epoch, batch_offset = restore_data_cursor(engine, batch_sampler, step - data_origin_step, grad_accum, logger,
                                              cfg["training"].get("bos_resume_policy", "strict"))
    frontier = getattr(engine, "giga_ready_resume_state", None)
    if (data_origin_step!=0 or epoch!=0 or batch_offset!=step or dist.get_world_size()!=256 or
            not frontier or frontier["consumed_ranges"] or not saved_order or
            not frontier.get("tar_usage_reference")):
        raise RuntimeError("copy17 requires the exact per-rank data frontier")
    if locality_enabled and (saved_order is None or getattr(engine, "giga_ready_resume_state", None) is None):
        # Legacy requests already delivered out of order retain their identities.
        # The new permutation starts after the latest consumed request on any rank.
        exact_cursor = (getattr(engine, "giga_data_cursor", None)
                        if getattr(engine, "giga_ready_resume_state", None) is not None else None)
        if getattr(batch_sampler, "optional_bos_policy", None) is not None:
            # Finite lanes retain epoch-zero permutations; the cursor skips
            # consumed requests without reactivating locality at the offset.
            activation_epoch, activation_batch = 0, 0
        else:
            activation_epoch, activation_batch = locality_activation(
                exact_cursor, epoch, batch_offset, steps_per_epoch)
        policy = {"version": 1, "block_samples": int(locality_cfg.get("block_samples", 128)),
                  "activation_epoch": activation_epoch, "activation_batch": activation_batch}
        batch_sampler.configure_tar_locality(policy, read_columns_fn=data.records.read_columns)
        if getattr(engine, "giga_ready_resume_state", None) is not None:
            engine.giga_ready_resume_state = dict(engine.giga_ready_resume_state,
                sampler_signature=sampler_signature(batch_sampler), tar_locality_order=policy)
    if locality_enabled:
        logger.info("TAR locality order: %s; legacy prefix retained, bucket quotas unchanged",
                    batch_sampler.tar_locality_order)
    batch_sampler.set_start_batch(batch_offset, epoch=epoch)
    if rank == 0:
        logger.info("📅 max_epochs=%d steps_per_epoch=%d total_steps=%d grad_accum=%d; 从 epoch=%d batch=%d step=%d 继续", max_epochs, steps_per_epoch, max_steps, grad_accum, epoch, batch_offset, step)
    # worker 卡死防护: NFS 偶发静默挂起 (read syscall 永不返回) 时, 默认 timeout=0 会让 rank
    # 永久卡在取 batch, 不抛异常也不触发 skip 机制, 其余 rank 在 skip_flag allreduce 上等满
    # NCCL watchdog 后全队团灭 (2026-11-19 20:21 n8 实测: step-216505 后 6 rank 卡 30min)。
    # timeout 到点抛 RuntimeError → skip 机制接住并重建 iterator, fail-fast 优于挂死。
    data_stream = make_training_data_stream(data, batch_sampler, cfg["training"], logger,
        epoch=epoch, batch_offset=batch_offset, resume_state=getattr(engine, "giga_ready_resume_state", None))
    tar_usage = None
    if locality_enabled:
        from optimizations.tar_usage import TarUsageTracker
        usage_reference = (getattr(engine, "giga_ready_resume_state", None) or {}).get("tar_usage_reference")
        tar_usage = TarUsageTracker.load(usage_reference) if usage_reference else TarUsageTracker()
        logger.info("TAR consumption table enabled; restored=%s samples=%d",
                    bool(usage_reference), tar_usage.consumed_samples)
    if engine.giga_ready_pipeline_enabled:
        ready_status = data_stream.wait_ready(int(cfg["training"].get("ready_min_batches", 8)),
            float(cfg["training"].get("ready_warmup_timeout_seconds", 180)))
        logger.info("数据预取水位: %s", ready_status)
        failed = torch.tensor([not ready_status["ready"]], device=device, dtype=torch.int32)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        if failed.item():
            data_stream.close()
            raise RuntimeError("至少一个 rank 未达到数据就绪水位；未进入训练循环，请检查 NFS/本地数据准备")
    samples_seen = int(getattr(engine, "giga_samples_seen", 0))

    wandb_run = None
    if rank == 0 and cfg["logging"]["wandb"]["enabled"]:
        try:
            wandb_dir = output_dir / "wandb"
            wandb_dir.mkdir(exist_ok=True)
            run_file = wandb_dir / "run.json"
            # 策略: 同一 output 永远复用同一个 wandb run —— id 持久化在 run.json, 所有重启以
            # resume="allow" 续写; 显式 step= 与云端曲线保持训练 step 对齐。
            # 已知边界: 从 ckpt 回滚恢复时本地 step 可能小于服务端已记录 step, wandb 会按单调性
            # 丢弃更早日志 (库的公开行为); 如需重建曲线, 删除 run.json 换新 run, 禁止改 wandb
            # 内部状态 (_starting_step/_local_step) 或重定义指标轴。
            # 新版 wandb 移除了 wandb.util.generate_id, uuid4().hex (32位) 满足 wandb run id 要求
            run_id = json.loads(run_file.read_text())["id"] if run_file.exists() else uuid.uuid4().hex
            run_file.write_text(json.dumps({"id": run_id}))
            wandb_run = wandb.init(project=cfg["logging"]["wandb"]["project"], name=cfg["logging"]["wandb"]["name"], id=run_id, resume="allow", dir=str(wandb_dir), config=cfg)
        except Exception as exc:
            # 云端被删/网络故障只降级为 console 日志, 训练不因此中断
            logger.warning("⚠️ wandb init 失败, 本次运行降级为 console 日志: %s", repr(exc))
            wandb_run = None

    swanlab_run = None
    if rank == 0 and cfg["logging"].get("swanlab", {}).get("enabled"):
        try:
            sl_cfg = cfg["logging"]["swanlab"]
            swanlab_dir = output_dir / "swanlab"
            swanlab_dir.mkdir(exist_ok=True)
            run_file = swanlab_dir / "run.json"
            previous = json.loads(run_file.read_text())
            if previous.get("id") != "7bfeeb30ce40460b8b76":
                raise ValueError("SwanLab source run changed")
            run_id, run_name = previous["id"], sl_cfg["name"]
            atomic_write(swanlab_dir / "run-copy17.json", lambda p: p.write_text(json.dumps(
                dict(id=run_id, resume_step=step, previous_id=previous["id"]))))
            logger.info("SwanLab run=%s name=%s resume_step=%d", run_id, run_name, step)
            swanlab_run = _resume_swanlab(logger, swanlab_key, project=sl_cfg["project"], name=run_name, id=run_id, log_dir=str(swanlab_dir), config=cfg)
        except Exception as exc:
            # 云端被删/网络故障只降级为 console 日志, 训练不因此中断
            logger.warning("SwanLab init failed (%s), continuing with console logging", type(exc).__name__)
            swanlab_run = None

    del swanlab_key
    sigma_bucket_ema = [float("nan")] * SIGMA_BUCKETS  # rank0: 各 sigma 桶 loss 的 EMA (α=0.1)
    log_every = int(cfg["logging"].get("log_every_n_steps", 1))
    monitor = TrainingMonitor(cfg, device, engine.module, mhc_enabled=mhc_config(cfg)["enabled"],
                              grad_clip_threshold=ds_config.get("gradient_clipping", 0.))
    sigma_monitor = SigmaMonitor(cfg, device)
    training_profiler = TrainingProfiler(cfg, output_dir, engine.module)
    monitor.profiler = training_profiler
    if rank == 0:
        logger.info("training monitoring enabled=%s mhc_diagnostics=%s every_n_steps=%d phase_timings=%s",
                    monitor.enabled, monitor.enabled and monitor.mhc_enabled, monitor.interval,
                    bool(cfg.get("monitoring", {}).get("phase_timings", False)))
        logger.info("sigma diagnostics enabled=%s every_n_steps=%d tensor_every_n_steps=%d",
                    sigma_monitor.enabled, sigma_monitor.interval, sigma_monitor.tensor_interval)
    pending_batch = None
    consecutive_batch_skips = 0
    max_consecutive_batch_skips = int(os.environ.get("GIGA_MAX_CONSECUTIVE_BATCH_SKIPS", "64"))
    # 编译预热: 用假数据把各分辨率桶的训练图在启动阶段全部编完, 避免训练中途遇到新变体时
    # 全队停顿 (重编译期间其余 rank 在梯度 allreduce 上干等)。文本长度经上方钳制恒 >=2,
    # 只存在唯一的符号化尺寸类, 每桶一次 forward+backward 即可编完整图 (含 FA3 段)。
    # 纯 forward+backward, 不做 optimizer.step 且事后清零梯度, 不碰数据迭代器/优化器状态/
    # 学习率; 各 rank 预热次数一致, 集合通信不会错位。
    # 预热只为 torch.compile 预编译变体服务; compile 关闭时直接跳过 —— 大模型下 warmup
    # batch (b=2) 自身就可能 OOM, 被上方 except 吞掉后受损的 CUDA 上下文会让后续 NCCL
    # 集合通信连环失败 (2026-11-11 MoE XL 实测), 不允许这个无收益路径运行。
    if regional_compile_requested:
        from optimizations.regional_compile import attach_regional_ops, warmup_regional_distributed
        regional_ops = attach_regional_ops(engine.module)
        # Isolated tensor-region backward: no DeepSpeed hooks, optimizer or RNG mutation.
        # Errors are fatal; do not suppress OOM or claim successful warmup after a failure.
        warmup_regional_distributed(engine.module, cfg, regional_ops, logger)
    elif not cfg["training"].get("torch_compile"):
        logger.info("⏭️ torch_compile=false, 跳过 compile warmup")
    else:
        warm_b = 2
        warm_dtype = next(engine.module.parameters()).dtype
        warm_text_dim = engine.module.text_in.in_features
        # stage_1 各分辨率桶对应的 latent 空间尺寸: Wan2.2 TI2V VAE 空间压缩 16 (48ch),
        # 512 桶→32x32 等, 256 桶→16x16 等; 720p→80x45, 1024→64x64。
        # 所有配置里的桶都要预热, 否则训练中首个该桶 batch 会现场冷编译, 单 rank 卡 10 分钟级。
        # 每桶配 短/长 两个文本长度把 inductor 小尺寸分界 (guard: b*L+b*C <= 1536 一类) 两类都编完
        warm_buckets = ((32, 32), (32, 24), (24, 32), (16, 16), (16, 12), (12, 16),
                        (80, 45), (45, 80), (64, 64))
        # inductor 对小尺寸还有内部分界 (guard: b*L+b*C <= 1536, 约 L<=368 一类), 因此每个桶
        # 用 短/长 两个文本长度把两个尺寸类都编完, 否则真实数据里的长 prompt batch 仍会触发
        # 每 rank 一次的现场重编译
        warm_lens = (8, 512)
        # 编译心跳: Inductor 单次编译内部无进度回调, 可能静默数分钟; 后台线程每 10s 打印
        # 已耗时和当前进度, 明确"在编译而不是卡死"
        warm_stop = threading.Event()
        warm_total = len(warm_buckets) * len(warm_lens)
        warm_state = {"idx": 0, "t0": time.time()}

        def _warmup_heartbeat() -> None:
            while not warm_stop.wait(10.0):
                elapsed = time.time() - warm_state["t0"]
                logger.info("⏳ 编译预热中... 已 %.0fs (%d/%d)", elapsed, min(warm_state["idx"] + 1, warm_total), warm_total)

        threading.Thread(target=_warmup_heartbeat, daemon=True).start()
        try:
            for warm_h, warm_w in tqdm(warm_buckets, desc="🔥 compile warmup", disable=rank != 0, dynamic_ncols=True):
                for warm_len in warm_lens:
                    warm_state["idx"] += 1
                    warm_img = torch.zeros(warm_b, engine.module.in_channels, 1, warm_h, warm_w, device=device, dtype=warm_dtype)
                    warm_t = torch.rand(warm_b, device=device) * 1000.0
                    warm_text = torch.randn(warm_b, warm_len, warm_text_dim, device=device, dtype=warm_dtype)
                    warm_mask = torch.ones(warm_b, warm_len, dtype=torch.bool, device=device)
                    warm_loss = engine(warm_img, warm_t, warm_text, warm_mask).float().mean()
                    engine.backward(warm_loss)
                    engine.zero_grad()
        except Exception:
            # 预热只是优化项, 失败绝不致命: 清零梯度后照常进入训练 (首步仍会正常编译)
            engine.zero_grad()
            logger.exception("⚠️ compile warmup 失败, 跳过预热继续训练")
        finally:
            warm_stop.set()
        logger.info("✅ compile warmup 结束 (耗时 %.0fs)", time.time() - warm_state["t0"])
    @torch.no_grad()
    def draw_prompts(captions, cursor):
        prompts = [str(c).strip() or tokenizer.eos_token for c in captions]
        drop = [False] * len(prompts)
        cfg_dropout = float(cfg["training"].get("cfg_dropout", 0.0))
        if cfg_dropout > 0:
            empty_prompt = tokenizer.eos_token or " "
            if cfg["training"].get("cpu_cfg_dropout", False):
                # Prompt decisions belong on CPU. Reading a CUDA bool
                # here waits for the just-enqueued VAE encode to finish.
                # Seed from the requested data cursor so restarts and
                # globally skipped batches do not shift this decision.
                drop_seed = (int(cfg.get("seed", 42)) + rank * 1_000_003
                             + cursor[0] * 1_000_000_007 + cursor[1])
                generator = torch.Generator(device="cpu").manual_seed(drop_seed)
                if len(prompts) == 4 and cfg['fast_185']['legacy_micro_batch'] == 4:
                    # Legacy requests formerly had one seed per sample.
                    drop = [bool(torch.rand(1, generator=generator.manual_seed(drop_seed+i))[0] < cfg_dropout)
                            for i in range(4)]
                else:
                    drop = (torch.rand(len(prompts), generator=generator) < cfg_dropout).tolist()
            else:
                drop = (torch.rand(len(prompts), device=device) < cfg_dropout).tolist()
            prompts = [empty_prompt if dropped else prompt for dropped, prompt in zip(drop, prompts)]
        return prompts, drop

    @torch.no_grad()
    def tokenize_prompts(prompts, drop):
        prompts = chat_format_prompts(tokenizer, prompts, tc.get("use_chat_template"), tc.get("enable_thinking", True))
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=tc.get("max_length", 512))
        return inputs, drop

    def tokenize_captions(captions, cursor):
        return tokenize_prompts(*draw_prompts(captions, cursor))

    @torch.no_grad()
    def encode_captions(captions, cursor, tokenized=None):
        with monitor.phase("text_encode"), data_step_info.phase("text_encode"):
            inputs, drop = tokenized if tokenized is not None else tokenize_captions(captions, cursor)
            inputs = inputs.to(device)
            text, mask = encode_text(text_encoder, inputs, tc.get("layer")), inputs.attention_mask.bool()
            # 钳到 >=2 token: dynamo 对 size 0/1 有 0/1 特化, L<=1 的退化 batch 会在单个 rank
            # 上现场触发冷编译 (00:53:11 卡死: rank0 编译 10min+, 其余 rank allreduce 等满 600s 团灭)。
            # 补零嵌入 + False mask, FA3 varlen 按 valid 长度跳过补位, 对训练数值无任何影响。
            if text.shape[1] < 2:
                text = torch.nn.functional.pad(text, (0, 0, 0, 2 - text.shape[1]))
                mask = torch.nn.functional.pad(mask, (0, 2 - mask.shape[1]))
        return text, mask, drop

    @torch.no_grad()
    def encode_pixels(batch):
        with monitor.phase("vae"), data_step_info.phase("vae"):
            pixels, posterior = fast.encode(batch)
            latents = (posterior.sample() - latents_mean) * latents_std_inv
            ref_args = {}
            if "references" in batch:
                from data.datasets.reference_edit import encode_references
                ref_args["reference_latents"] = encode_references(vae, batch["references"], latents_mean, latents_std_inv, dtype)
        return pixels, latents, ref_args

    def diffusion_draws(latents):
        sigma = sigma_sampler(latents, engine.module.patch_size)
        noise = torch.randn_like(latents)
        return sigma, noise

    def prepare_microbatch(batch):
        if len(batch['captions']) == 4 and cfg['fast_185']['legacy_micro_batch'] == 4:
            # Retain the per-sample VAE posterior, sigma and noise draw order.
            # Only Qwen and the trainable DiT use the full legacy batch.
            from runtime185 import subset
            rows = []
            for i in range(4):
                x, z, refs = encode_pixels(subset(batch, i, 1))
                if refs:
                    raise RuntimeError("unexpected references in legacy T2I")
                rows.append((x, z, *diffusion_draws(z)))
            x, z, sigma, noise = [torch.cat(v, dim=0) for v in zip(*rows)]
            return x, z, {}, sigma, noise
        pixels, latents, refs = encode_pixels(batch)
        return pixels, latents, refs, *diffusion_draws(latents)

    def fetch_microbatch(index, pending=None):
        started = time.perf_counter()
        batch = next_training_batch(data_stream, device, logger, next_step, index, pending,
                                    allow_empty=0 < index < grad_accum, fetch_trace=fetch_trace)
        cursor = (data_stream.epoch, data_stream.batch_offset)
        wall = time.perf_counter() - started
        read = data_stream.last_fetch_seconds
        data_step_info.record_fetch(wall, read)
        return batch, cursor, wall, read

    text_stream = None
    cpu_dropout = cfg["training"].get("cpu_cfg_dropout", False)
    if mix is None and cfg["training"].get("prefetch_text_encoding", False):
        # With CUDA CFG dropout, encoding early would reorder the training RNG draws.
        # cpu_cfg_dropout 的种子绑定 batch_offset, 与调用顺序无关, 因此预取可跨 step 边界:
        # 最后一个 micro 取出的下一 step 首个 batch, 在本步 backward/optimizer 期间完成文本编码。
        if cpu_dropout or not cfg["training"].get("cfg_dropout", 0.0):
            text_stream = torch.cuda.Stream(device=device)
            logger.info("Text encoder lookahead enabled (grad_accum=%d, prefetch_sorted_first=%s)",
                        grad_accum, cfg["training"].get("prefetch_sorted_first", False))
        else:
            logger.info("Text encoder running serially (CUDA CFG dropout)")

    text_launcher = None
    if cfg["training"].get("qwen_launch_thread", False):
        from optimizations.qwen_launch import QwenLauncher
        if (text_stream is None or tc.get("type") != "qwen3_5" or text_encoder.training
                or not cfg["training"].get("sort_microbatches_by_cost", False)
                or not cfg["training"].get("prefetch_sorted_first", False)):
            raise ValueError("qwen_launch_thread requires frozen Qwen3.5 and sorted, precise text lookahead")
        text_launcher = QwenLauncher(device, text_stream, text_encoder, encode_captions)
        cleanup.callback(text_launcher.close)
        logger.info("Qwen lookahead launch thread enabled")

    data_step_info.stream = data_stream
    progress = None
    if rank == 0 and not data_step_info.enabled:
        progress = tqdm(total=max_steps, initial=step, dynamic_ncols=True, desc="🚂 stage_1")
    throughput_window = collections.deque()  # (时刻, 累计样本), 60s 滑动窗口算 samples/s
    lookahead = None  # (requests in arrival order, encoded text, optional sorted CPU plan)
    fast = Policy(cfg, engine, device, rank, _giga_transformer, vae, dtype, text_encoder, logger)
    cleanup.callback(fast.close)
    import slow16
    fast.diag = slow16.create(cfg, rank, step, torch.cuda)
    cleanup.callback(fast.diag.close)
    cpu_plan = None
    if cfg["training"].get("overlap_second_micro_cpu_plan", False):
        from optimizations.cpu_plan16 import CpuPlan
        if (text_stream is None or not cpu_dropout or not tokenizer.is_fast
                or getattr(tokenizer.backend_tokenizer.model, "dropout", None) not in (None, 0)
                or tc.get("type") != "qwen3_5"
                or not cfg["training"].get("sort_microbatches_by_cost")
                or not cfg["training"].get("prefetch_sorted_first")):
            raise ValueError("CPU plan requires fast Qwen tokenizer, CPU CFG and sorted precise lookahead")
        cpu_plan = CpuPlan()
        cleanup.callback(cpu_plan.close)
    if rank==0:
        logger.info("copy17 overlap_second_micro_cpu_plan=%s async_snapshot_export=%s",
                    cpu_plan is not None, exports is not None)
        logger.info("copy17 static reduce_bucket_size=256000000 overlap=profile manual_gc_interval=%s diagnostics=%s", cfg["training"]["manual_gc_interval"],type(fast.diag).__name__)
    gc_policy.start(step, rank, logger, device)
    while step < max_steps and not getattr(data_stream, "quota_exhausted", False):
        next_step = step + 1
        fast.diag.begin(next_step)
        data_step_info.begin()
        fetch_trace = [] if data_step_info.enabled else None
        data_step_info.fetch_trace = fetch_trace
        if fetch_trace is not None and getattr(fast.diag, "row", None) is not None:
            fast.diag.row["fetch_trace"] = fetch_trace
        if "training_profiler" in locals():
            training_profiler.begin_update(next_step)
        monitoring_step = monitor.begin_update(next_step)
        sigma_monitor.begin_update(next_step)
        readout_payload = {}
        skipped_this_update = 0
        data_wait_seconds = data_wait_max = data_read_seconds = data_read_max = 0.0
        data_requests = 0
        updates_before = engine.global_steps
        micro_moe_aux = []
        micro_bucket_sums = torch.zeros(SIGMA_BUCKETS, device=device)
        micro_bucket_counts = torch.zeros(SIGMA_BUCKETS, device=device)
        last_captions = None
        lr_now = set_lr(client_optimizer, ds_optimizer, next_step, cfg["training"])
        if getattr(engine.module, "has_moe", False):
            engine.module.set_moe_routing_step(next_step)
        # Keep validation/checkpoint boundaries free of staged CPU windows.
        checkpoint_due = next_step % cfg["training"].get("checkpointing_steps", 1000) == 0
        # Admit the entire CPU window before preparing any training draws.
        staged = None
        window = []
        prepared_text = None
        local_samples = 0
        admitted, edit_admitted = 0, 0
        while len(window) < 1:
            if mix and mix.wants_edit(samples_seen + admitted, mix.seen + edit_admitted):
                ordinal = mix.seen + edit_admitted + rank
                started = time.perf_counter()
                try:
                    batch = mix.rows.batch(ordinal)
                    edit_error = None
                except Exception as exc:
                    batch, edit_error = None, exc
                    logger.exception("Could not read edit ordinal %d", ordinal)
                failed = torch.tensor(int(edit_error is not None), device=device)
                dist.all_reduce(failed, op=dist.ReduceOp.MAX)
                if failed.item():
                    raise RuntimeError("Edit batch failed on at least one rank") from edit_error
                seconds = time.perf_counter() - started
                request = (batch, (0, ordinal), seconds, seconds)
            elif lookahead is None:
                request = fetch_microbatch(len(window), pending_batch)
            else:
                requests, prepared_text, staged = lookahead
                request = requests.popleft()
                if not requests:
                    lookahead = None
            batch, cursor, fetch_seconds, read_seconds = request
            data_wait_seconds += fetch_seconds
            data_wait_max = max(data_wait_max, fetch_seconds)
            data_read_seconds += read_seconds
            data_read_max = max(data_read_max, read_seconds)
            data_requests += 1
            if batch is None or "references" not in batch:
                pending_batch = None
            if batch is None:
                raise RuntimeError("missing tagged update")
            consecutive_batch_skips = 0
            if mix:
                if "references" in batch:
                    edit_admitted += dist.get_world_size()
                    admitted += dist.get_world_size()
                else:
                    count = torch.tensor(0 if batch.get("_optional_bos_padding") else len(batch["captions"]), device=device)
                    dist.all_reduce(count)
                    admitted += int(count.item())
            window.append((batch, cursor))
            if not batch.get("_optional_bos_padding"):
                local_samples += len(batch["pixel_values"])

        if getattr(data_stream, "quota_exhausted", False):
            # The entire accumulation window is fetched before backward, so
            # rollback needs no optimizer/micro-step surgery.
            for unfinished, _ in reversed(window):
                if "references" not in unfinished:
                    data_stream.defer_batch(unfinished)
            set_lr(client_optimizer, ds_optimizer, step, cfg["training"])
            break

        # Data counts, MiB and queue depth travel with the existing
        # loss/sigma reduction; no extra GPU synchronization is needed.
        window = fast.begin(window[0], staged, next_step)
        fast.before_update(ema)
        grad_accum = len(window)
        window_io = data_step_info.measure_window(window)
        local_io = data_step_info.reduction_input(window_io)
        if local_io is None:
            micro_metrics = torch.zeros(3, device=device)
        else:
            micro_metrics = torch.tensor([0., 0., 0., *local_io.values()], device=device, dtype=torch.float32)
        bucket_offset = micro_metrics.numel()
        if mix:
            task_metrics = torch.zeros(4, device=device)
        loss_scale = sample_loss_scale(local_samples, grad_accum, device)
        validation_due = (cfg["validation"].get("enabled", True) and
                          next_step % int(cfg["validation"].get("every_n_steps", 1000)) == 0)
        if (next_step < max_steps and not validation_due and not checkpoint_due and
                text_stream is not None and hasattr(data_stream, "prepare_ordered")):
            data_stream.prepare_ordered()
        plan = None
        if cfg["training"].get("sort_microbatches_by_cost", False):
            if mix is not None or text_stream is None:
                raise ValueError("Microbatch sorting requires text lookahead and an unmixed training stream")
            if staged is None:
                plan = order_microbatches(window, prepared_text, tokenize_captions, prepare_microbatch)
            else:
                # Only tokenization ran early. Draw VAE/sigma/noise in delivery order.
                plan = staged
                staged = None
                for entry in sorted(plan, key=lambda item: item.source_index):
                    entry.inputs = prepare_microbatch(entry.batch)
                plan[0].cached = prepared_text
                del entry
            window = [(entry.batch, entry.cursor) for entry in plan]
            if prepared_text is not None and plan[0].cached is None:
                # The displaced lookahead and the new first encode share Qwen graph buffers.
                torch.cuda.current_stream(device).wait_stream(text_stream)
            prepared_text = plan[0].cached
        for micro_idx, (batch, cursor) in enumerate(window):
            fast.micro(micro_idx)
            padding = batch.get("_optional_bos_padding", False)
            captions = batch["captions"]
            last_captions = captions
            if plan is None:
                pixels, latents, ref_args = encode_pixels(batch)
            else:
                pixels, latents, ref_args, sigma, noise = plan[micro_idx].inputs
            with torch.no_grad():
                if prepared_text is None:
                    text, mask, cfg_dropped = encode_captions(captions, cursor, plan[micro_idx].tokens if plan else None)
                else:
                    train_stream = torch.cuda.current_stream(device)
                    train_stream.wait_stream(text_stream)
                    text, mask, cfg_dropped = prepared_text
                    text.record_stream(train_stream)
                    mask.record_stream(train_stream)
            data_step_info.record_shape(pixels, text.shape[1])
            if plan is None:
                sigma, noise = diffusion_draws(latents)
            xt = (1 - sigma[:, None, None, None, None]) * latents + sigma[:, None, None, None, None] * noise
            next_requests = None
            next_plan = None
            next_input = None
            planning = False
            if text_stream is not None:
                if micro_idx + 1 < grad_accum:
                    next_input = window[micro_idx + 1]
                elif next_step < max_steps and not validation_due:
                    precise = plan is not None and cfg["training"].get("prefetch_sorted_first", False)
                    if not precise or not checkpoint_due:
                        if cpu_plan is not None and grad_accum == 2 and precise:
                            cpu_plan.start(fast, fetch_microbatch, draw_prompts, tokenize_prompts,
                                           order_microbatches, next_step, getattr(fast.diag, "row", None))
                            planning = True
                        else:
                            next_requests, next_plan, next_input = fast.prefetch(
                                fetch_microbatch, tokenize_captions, order_microbatches)
                if planning or next_input is not None:
                    text_stream.wait_stream(torch.cuda.current_stream(device))
            _fetch_mark(fetch_trace, "before_fw")
            fast.diag.mark("fw_start")
            with monitor.phase("dit_forward"), data_step_info.phase("dit_forward"):
                pred = engine(xt.to(dtype), sigma * 1000, text, mask, **ref_args)
            fast.diag.mark("fw_end")
            diff_sq = (pred.float() - (noise - latents).float()).square()
            per_sample_loss = diff_sq.flatten(1).mean(1)
            loss = pred.flatten()[:0].sum().float() if padding else per_sample_loss.sum() * loss_scale
            # MoE router aux loss (load_balance/z_loss 等, 各层权重已在 MoEFFN 内乘好):
            # 加入总 loss 一起 backward, aux 权重相对主 loss 很小 (~1e-2 量级), 不影响主任务收敛
            moe_aux_list = getattr(engine.module, "moe_aux_losses", None)
            if moe_aux_list and not padding:
                moe_aux_total = torch.stack(moe_aux_list).mean()
                loss = loss + moe_aux_total
                micro_moe_aux.append(moe_aux_total.detach())
            prepared_text = None
            text_future = None
            if planning:
                next_requests, next_plan, next_input = cpu_plan.finish()
                dispatch_start = time.perf_counter()
            if next_input is not None and next_input[0] is not None:
                next_batch, next_cursor = next_input
                # A cross-update lookahead may now belong to a later slot. Use it exactly once.
                upcoming = next_plan[0] if next_plan else None
                if plan and next_requests is None:
                    upcoming = plan[micro_idx + 1]
                if upcoming and upcoming.cached is not None:
                    prepared_text = upcoming.cached
                elif text_launcher is not None and upcoming and text_launcher.can_submit(upcoming.tokens):
                    text_future = text_launcher.submit(next_batch["captions"], next_cursor, upcoming.tokens)
                else:
                    with torch.cuda.stream(text_stream):
                        prepared_text = encode_captions(next_batch["captions"], next_cursor,
                                                        upcoming.tokens if upcoming else None)
            if planning and cpu_plan.stats is not None:
                cpu_plan.stats.update(qwen_dispatch_ms=(time.perf_counter()-dispatch_start)*1000,
                                      qwen_thread=text_future is not None)
            _fetch_mark(fetch_trace, "before_bw")
            fast.diag.mark("bw_start")
            with monitor.phase("backward"), data_step_info.phase("backward"):
                engine.backward(loss)
            fast.diag.mark("bw_end")
            fast.backward_done()
            if next_plan is not None:
                fast.stage(next_plan)
            # Gather on all ranks, only at the sampled accumulation boundary.
            sample_readout = (monitor.mhc_enabled and monitoring_step
                              and engine.is_gradient_accumulation_boundary())
            readout_before = capture_readout_before_step(engine.module.readout) if sample_readout else None
            # Advance DeepSpeed's micro-step counter after every successful backward.
            fast.diag.mark("optimizer_start")
            with monitor.phase("optimizer"), data_step_info.phase("optimizer"):
                engine.step()
            fast.diag.mark("optimizer_end")
            # Join host submission before publishing lookahead or ending this
            # update's metrics. GPU completion remains ordered by wait_stream
            # at consumption. Propagate worker errors without retrying a batch.
            if text_future is not None:
                join_start = time.perf_counter()
                prepared_text = text_future.result()
                if planning and cpu_plan.stats is not None:
                    cpu_plan.stats["qwen_host_join_ms"] = (time.perf_counter()-join_start)*1000
                text_future = None
            if next_requests is not None:
                lookahead = next_requests, prepared_text, next_plan
            if tar_usage is not None and not padding and not ref_args:
                tar_usage.record_batch(batch)
            if sample_readout:
                readout_payload = readout_update_metrics(engine.module.readout, readout_before)
            if padding:
                continue
            if mix:
                offset = 2 if ref_args else 0
                task_metrics[offset] += per_sample_loss.detach().sum()
                task_metrics[offset+1] += len(captions)
            visual_tokens = math.prod(latents.shape[-3:]) + sum(math.prod(r.shape[-3:]) for r in ref_args.get("reference_latents", ()))
            monitor.record_micro(latents.shape[0], visual_tokens // math.prod(engine.module.patch_size), mask, text.shape[1])
            sigma_monitor.record_micro(sigma, per_sample_loss, mask, cfg_dropped,
                                       (pixels.shape[-1], pixels.shape[-2]),
                                       prediction=pred, latents=latents, noise=noise)
            micro_metrics[0] += per_sample_loss.detach().sum()
            micro_metrics[1] += sigma.detach().sum()
            micro_metrics[2] += latents.shape[0]
            bins = (sigma.detach() * SIGMA_BUCKETS).long().clamp_(0, SIGMA_BUCKETS - 1)
            micro_bucket_sums.scatter_add_(0, bins, per_sample_loss.detach().float())
            micro_bucket_counts.scatter_add_(0, bins, torch.ones_like(per_sample_loss, dtype=torch.float32))
        del plan  # Release cached lookahead and per-window inputs before validation/checkpointing.
        if engine.global_steps != updates_before + 1:
            raise RuntimeError("Expected exactly one optimizer update per training step")
        if ema is not None:
            ema.update(engine)
        step = next_step
        # One small collective/copy for loss, sigma and all diagnostic bins.
        # Per-bin .item() calls otherwise create a series of tiny CUDA launches
        # and host round trips at every logged update.
        global_metrics = torch.cat((micro_metrics, micro_bucket_sums, micro_bucket_counts))
        if mix:
            global_metrics = torch.cat((global_metrics, task_metrics))
        fast.diag.mark("sync_start")
        with data_step_info.phase("metric_sync", gpu=False):
            dist.all_reduce(global_metrics)
            global_metrics = global_metrics.tolist()
        fast.diag.mark("sync_end")
        # The existing all-reduce and host read align ranks without another barrier.
        if cfg["training"].get("manual_gc_interval", 0):
            gc_policy.after_update(step)
        metric_loss, metric_sigma, metric_samples = global_metrics[:3]
        fast.finish(metric_samples, step, ema, metric_loss, next_plan=next_plan)
        fast.diag.end(fast.arm, len(engine.module._ac_block_ids), data_wait_seconds, checkpoint_due or validation_due)
        global_io = dict(zip(local_io, global_metrics[3:bucket_offset])) if local_io is not None else None
        bucket_sums = global_metrics[bucket_offset:bucket_offset + SIGMA_BUCKETS]
        bucket_counts = global_metrics[bucket_offset + SIGMA_BUCKETS:bucket_offset + 2 * SIGMA_BUCKETS]
        if mix:
            mix.seen += int(global_metrics[-1])
        samples_seen += int(metric_samples)
        engine.giga_samples_seen = samples_seen
        loss_value = metric_loss / metric_samples
        sigma_mean = metric_sigma / metric_samples
        step_data = data_step_info.end(step, window_io, global_totals=global_io)
        perf_payload = monitor.end_update(step, lr=lr_now, loss=loss_value,
            grad_norm=engine.get_global_grad_norm() if monitoring_step else None,
            skipped_batches=skipped_this_update, data_requests=data_requests,
            data_wait_seconds=data_wait_seconds, data_wait_max_seconds=data_wait_max,
            data_read_seconds=data_read_seconds, data_read_max_seconds=data_read_max)
        if rank == 0 and perf_payload and hasattr(data_stream, "metrics"):
            bos_payload = data_stream.metrics()
            perf_payload.update(bos_payload)
            logger.info("bos_async step=%d metrics=%s", step, json.dumps(bos_payload, sort_keys=True),
                        extra={"file_only": data_step_info.enabled})
        regional_ops = getattr(engine.module, "_regional_ops", None)
        if regional_ops is not None and perf_payload:
            regional_payload = regional_ops.metrics()
            perf_payload.update(regional_payload)
            if rank == 0:
                logger.info("regional_compile step=%d metrics=%s", step,
                            json.dumps(regional_payload, sort_keys=True))
        perf_payload.update(readout_payload)
        sigma_payload = sigma_monitor.end_update(step)
        perf_payload.update(sigma_payload)
        if rank == 0 and sigma_payload:
            logger.info("sigma_diagnostics step=%d metrics=%s", step,
                        json.dumps(sigma_payload, sort_keys=True, allow_nan=False), extra={"file_only": True})
        if readout_payload:
            logger.info("readout step=%d diagnostics=%s", step,
                        json.dumps(readout_payload, sort_keys=True, allow_nan=False))
        if rank == 0:
            now = time.perf_counter()
            throughput_window.append((now, samples_seen))
            while len(throughput_window) > 2 and (now - throughput_window[0][0]) > 60.0:
                throughput_window.popleft()
            throughput_value = None
            if len(throughput_window) >= 2:
                dt = now - throughput_window[0][0]
                ds = samples_seen - throughput_window[0][1]
                if dt > 1e-6:
                    throughput_value = ds / dt
            if step_data is not None:
                display_step_panel(format_data_panel(
                    step_data, total=max_steps, loss=loss_value, lr=lr_now, sigma_mean=sigma_mean,
                    samples_per_s=throughput_value, samples_seen=samples_seen, color=console_color,
                    sigma_payload=sigma_payload,
                ))
            elif progress is not None:
                throughput = "--" if throughput_value is None else f"{throughput_value:.1f}"
                progress.set_postfix(loss=f"{loss_value:.5f}", lr=f"{lr_now:.2e}",
                                     samples=samples_seen, samples_per_s=throughput, refresh=False)
                progress.update(1)
        if step % log_every == 0 or perf_payload:
            data_hash = hashlib.md5("\x1f".join(last_captions).encode("utf-8")).hexdigest()[:8]
            log_training_step(
                logger, rank, step, max_steps, loss=loss_value, lr=lr_now, sigma_mean=sigma_mean,
                data_hash=data_hash, samples_per_s=throughput_value if rank == 0 else None,
                display=None if step_data is not None else display_step_panel, color=console_color,
                sigma_payload=sigma_payload,
            )
            if rank == 0 and (wandb_run or swanlab_run):
                payload = {"train/loss": loss_value, "train/lr": lr_now, "train/sigma_mean": sigma_mean, "train/samples": samples_seen}
                if mix:
                    for i, task in enumerate(("t2i", "ref2i")):
                        loss_sum, count = global_metrics[-4:][2*i:2*i+2]
                        payload[f"train/{task}_samples"] = int(count)
                        if count:
                            payload[f"train/{task}_loss"] = loss_sum / count
                    payload["train/ref2i_sample_fraction"] = mix.seen / samples_seen
                # 全局吞吐 (samples_seen 是 all_reduce 后的全局计数, 多机多卡直接正确)
                if throughput_value is not None:
                    payload["train/samples_per_s"] = round(throughput_value, 2)
                payload.update(perf_payload)
                # MoE router aux (只记本 rank 均值; 跨 rank 一致性靠 validation collector 全量统计)
                if micro_moe_aux:
                    payload["train/moe/aux_loss"] = torch.stack(micro_moe_aux).mean().item()
                    comps = {}
                    for block in engine.module.blocks:
                        for key, value in (getattr(block.ff, "last_auxiliary_components", None) or {}).items():
                            comps[key] = comps.get(key, 0.0) + float(value)
                    for key, value in comps.items():
                        payload[f"train/moe/aux_{key}"] = value / len(engine.module.blocks)
                for i in range(SIGMA_BUCKETS):
                    if bucket_counts[i] <= 0:
                        continue
                    bucket_loss = bucket_sums[i] / bucket_counts[i]
                    if math.isfinite(bucket_loss):
                        prev = sigma_bucket_ema[i]
                        sigma_bucket_ema[i] = bucket_loss if not math.isfinite(prev) else 0.9 * prev + 0.1 * bucket_loss
                    payload[f"train/loss_sigma_{i / 10:.1f}-{(i + 1) / 10:.1f}"] = sigma_bucket_ema[i]
                if wandb_run:
                    _safe_log(wandb, wandb_run, payload, step)
                if swanlab_run:
                    _safe_log(swanlab, swanlab_run, {**payload, **data_supply_metrics(step_data, max_steps)}, step)
        if "training_profiler" in locals():
            training_profiler.end_update()
        fixed_due = (cfg["validation"].get("enabled", True)
                     and cfg["validation"].get("fixed", {}).get("enabled", False)
                     and step % int(cfg["validation"]["fixed"].get("every_n_steps", cfg["validation"].get("every_n_steps", 1000))) == 0)
        validation_scope = (validation_context(engine) if validation_due or fixed_due else nullcontext())
        with validation_scope:
            if validation_due:
                # 验证是独立的 20 步扩散推理: 先把训练碎片还回去, 防止验证阶段 OOM (每 5000 步一次, 代价可忽略)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if mix:
                    validation_batch = mix.rows.batch(rank)
                else:
                    pending_batch = next_training_batch(data_stream, device, logger, step, "validation")
                    validation_batch = subset(pending_batch,0,1) if pending_batch is not None else None
                if validation_batch is not None and not validation_batch.get("_optional_bos_padding"):
                    if rank == 0:
                        logger.info("🔍 step=%d 每卡对 next batch 推理", step)
                    # 验证是纯前向、无集合通信, 单 rank 失败不影响其他 rank; 兜底避免 val OOM 带崩整个作业
                    try:
                        run_next_batch_validation(engine, vae, tokenizer, text_encoder, device, dtype, validation_batch, step, rank, cfg, output_dir, logger, wandb_run, swanlab_run)
                    except Exception as exc:
                        logger.warning("⏭️ step=%d 验证异常, 跳过本步验证 (训练继续): %s", step, repr(exc))
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
            if fixed_due:
                run_fixed_validation(engine, vae, tokenizer, text_encoder, device, dtype, step, rank,
                                     cfg, output_dir, logger, wandb_run, swanlab_run)
        if validation_due:
            # When both validations run, the fixed suite already synchronized
            # the completed rank artifacts before the HTML collector reads them.
            if checkpoint_distributed() and not fixed_due:
                dist.barrier()
            if rank == 0:
                from optimizations.validation_preview import log_validation_preview

                try:
                    log_validation_preview(output_dir / "validation" / f"step-{step:08d}", logger)
                except OSError:
                    if not cfg["training"].get("checkpoint_fallback_root"):
                        raise
                    logger.exception("无法保存验证预览，继续执行 checkpoint")
        if checkpoint_due or step == max_steps:
            # Rewind all delivered but unconsumed batches when saving the cursor.
            unconsumed = [r[0] for r in lookahead[0] if r[0] is not None] if lookahead else []
            def prepare_cursor(root, run):
                if cfg["training"].get("ready_data_pipeline", False):
                    from optimizations.ready_data_stream import gather_data_state
                    if tar_usage is not None:
                        data_stream.tar_usage_reference = run(lambda: tar_usage.save(root / "tar_usage", step, rank))
                    engine.giga_data_cursor = gather_data_state(data_stream, pending_batch=pending_batch,
                                                                unconsumed_batches=unconsumed)
                else:
                    engine.giga_data_cursor = data_stream.state_dict(
                        pending_batch=int(pending_batch is not None) + len(unconsumed))
                if mix:
                    engine.giga_data_cursor["reference_mix"] = mix.state_dict()
                stamp_data_origin(engine)

            saved_root = save_training_snapshot(engine, checkpoint_dir, output_dir, step, samples_seen, ema,
                                                 training=cfg["training"], prepare_cursor=prepare_cursor)
            if rank == 0:
                try:
                    prune_state_checkpoints(saved_root / "checkpoints" / "state",
                                            int(cfg["training"].get("state_checkpoints_keep", 2)))
                except OSError:
                    logger.exception("copy17 prune failed, retained state")
            dist.barrier()

    gc_policy.close()
    if getattr(data_stream, "optional_bos", False):
        # Save the real completed update and exact remaining quotas. Early end
        # never pretends that unavailable BOS was trained or increments step.
        from optimizations.ready_data_stream import gather_data_state
        unconsumed = [r[0] for r in lookahead[0] if r[0] is not None] if lookahead else []
        def prepare_final_cursor(root, run):
            if tar_usage is not None:
                data_stream.tar_usage_reference = run(lambda: tar_usage.save(root / "tar_usage", step, rank))
            engine.giga_data_cursor = gather_data_state(data_stream, pending_batch=pending_batch,
                                                        unconsumed_batches=unconsumed)
            if mix:
                engine.giga_data_cursor["reference_mix"] = mix.state_dict()
            stamp_data_origin(engine)

        saved_root = save_training_snapshot(engine, checkpoint_dir, output_dir, step, samples_seen, ema,
                                             training=cfg["training"], prepare_cursor=prepare_final_cursor)
        summaries = [None] * dist.get_world_size()
        dist.all_gather_object(summaries, data_stream.summary(pending_batch=pending_batch, unconsumed_batches=unconsumed))
        if rank == 0:
            summary_path = saved_root / f"optional_bos_step-{step}.json"
            summary_path.write_text(json.dumps({"step": step, "planned_max_steps": max_steps,
                "early_end": data_stream.quota_exhausted, "rank_quotas": summaries}, indent=2))
            logger.info("Optional BOS finished at step=%d / planned=%d; quotas saved to %s", step, max_steps, summary_path)
        dist.barrier()

    training_profiler.close()
    if tar_usage is not None and getattr(engine, "_last_checkpoint_step", None) != step:
        tar_usage.save(output_dir / "tar_usage", step, rank)
    data_stream.close()
    if progress is not None:
        progress.close()
    if wandb_run:
        wandb.finish()
    if swanlab_run:
        try:
            swanlab.finish()
        except Exception as exc:  # 收尾失败不影响退出状态
            print(f"⚠️ swanlab finish 失败 (忽略): {type(exc).__name__}", file=sys.stderr)

    if exports is not None:
        collective(lambda: exports.drain() if rank == 0 else None)


if __name__ == "__main__":
    from contextlib import ExitStack
    with ExitStack() as cleanup:
        main(cleanup)
