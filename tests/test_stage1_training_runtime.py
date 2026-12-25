"""Regression tests for stage_1 accumulation, worker recovery and sample accounting."""
import ast
from contextlib import nullcontext
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
import uuid
from unittest.mock import Mock, patch

import numpy as np
import psutil
import torch
import torch.distributed as dist


SOURCE = Path(os.environ.get("GIGA_TRAIN_SOURCE", Path(__file__).resolve().parents[1] / "scripts/train/train_giga_exp.py"))
sys.path.insert(0, str(SOURCE.parents[2]))
TREE = ast.parse(SOURCE.read_text())
HELPERS = {"_safe_log", "_data_error_category", "TrainingDataStream", "next_training_batch", "sample_loss_scale", "set_lr",
           "_read_checkpoint_metadata", "_read_weight_metadata", "save_pure_weights", "save_training_snapshot", "load_pure_weights",
           "atomic_write", "save_torch_weights", "sampler_signature", "restore_data_cursor",
           "checkpoint_distributed", "load_weight_candidates", "fixed_validation_plan",
           "run_fixed_validation", "run_next_batch_validation", "wan_latent_stats",
           "parse_muon_lr", "MuonAdamW", "build_optimizer", "build_deepspeed_config", "order_microbatches", "prefetch_microbatches"}


def identity_collate(batch):
    return batch


def helper_namespace(distributed=None):
    namespace = dict(nullcontext=nullcontext, validation_context=lambda engine: nullcontext(), torch=torch, dist=distributed or SimpleNamespace(all_reduce=lambda *a, **k: None,
                     ReduceOp=SimpleNamespace(MAX=None), is_available=lambda: False), time=time, logging=logging, Path=Path,
                     json=json, re=re, os=os, uuid=uuid, hashlib=hashlib, collate=identity_collate, _dist_rank=lambda: 0,
                     _semantic_metadata=lambda module: module.semantic_metadata(),
                     _warn_semantic_mismatch=lambda *a: None)
    nodes = [n for n in TREE.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in HELPERS]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace


class FixedSampler:
    def __init__(self, size):
        self.size, self.epoch, self.start_batch = size, 0, 0

    def set_start_batch(self, offset, epoch=0):
        self.start_batch, self.epoch = offset, epoch

    def __iter__(self):
        return iter([[i] for i in range(self.start_batch, self.size)])

    def __len__(self):
        return self.size


class BlockingDataset:
    def __init__(self, pid_file):
        self.pid_file = pid_file

    def __len__(self):
        return 5

    def __getitem__(self, index):
        if index == 0:
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            Path(self.pid_file).write_text(str(child.pid))
            time.sleep(60)
        return index


class DataError(RuntimeError):
    category = "corrupt"


class RuntimeTests(unittest.TestCase):
    def test_zero_override_and_adam_resume(self):
        ns = helper_namespace()
        ns["ROOT"] = SOURCE.parents[2]
        train = {"batch_size_per_device": 4, "gradient_accumulation_steps": 4,
                 "learning_rate": 8.e-5, "muon": {"enabled": False}}
        cfg = {"training": train, "distributed": {"config": "configs/zero2_qwen35_9b_dense_160.json"}}
        base = ns["build_deepspeed_config"](cfg, 256)
        self.assertEqual(base["train_batch_size"], 4096)
        cfg["distributed"]["zero_optimization"] = {"overlap_comm": True, "reduce_bucket_size": 256000000}
        tuned = ns["build_deepspeed_config"](cfg, 256)
        base["zero_optimization"].update(cfg["distributed"]["zero_optimization"])
        self.assertEqual(tuned, base)
        model = torch.nn.Linear(4, 3)
        old = ns["build_optimizer"](model, train)
        model(torch.ones(2, 4)).sum().backward()
        old.step()
        state = old.state_dict()
        new = ns["build_optimizer"](model, dict(train, adam={"fused": True, "foreach": False}))
        new.load_state_dict(state)
        self.assertIs(new.param_groups[0], new.adam.param_groups[0])
        self.assertTrue(new.param_groups[0]["fused"])
        self.assertFalse(new.param_groups[0]["foreach"])
        self.assertFalse(state["adam"]["param_groups"][0]["fused"])
        for parameter in model.parameters():
            self.assertEqual(new.adam.state[parameter]["step"].item(), 1)
            torch.testing.assert_close(new.adam.state[parameter]["exp_avg"], old.adam.state[parameter]["exp_avg"])
        new.step()
        self.assertEqual(new.adam.state[model.weight]["step"].item(), 2)

    def test_packed_training_config(self):
        import yaml
        ns = helper_namespace()
        ns["ROOT"] = SOURCE.parents[2]
        cfg = yaml.safe_load((ns["ROOT"] / "configs/stage_1_5b_qwen35_9b_tar.yaml").read_text())
        self.assertEqual(cfg["distributed"]["cuda_device_max_connections"], 8)
        for key in ("cpu_cfg_dropout", "prefetch_text_encoding", "prefetch_sorted_first", "sort_microbatches_by_cost"):
            self.assertIs(cfg["training"][key], True)
        self.assertIs(cfg["training"]["qwen_launch_thread"], True)
        for size in (16, 256):
            ds = ns["build_deepspeed_config"](cfg, size)
            self.assertIs(cfg["model"]["packed_dit"], True)
            self.assertIs(cfg["model"]["fused_ops"], True)
            self.assertEqual(set(cfg["dataset"]["bucket_batch_sizes"].values()), {5})
            self.assertEqual(ds["train_micro_batch_size_per_gpu"], 5)
            self.assertEqual(ds["gradient_accumulation_steps"], 3)
            self.assertEqual(ds["train_batch_size"], 15 * size)
            legacy = dict(cfg, training=dict(cfg["training"], batch_size_per_device=4,
                                             gradient_accumulation_steps=4))
            self.assertEqual(ns["build_deepspeed_config"](legacy, size)["train_batch_size"], 16 * size)
            self.assertIs(ds["prescale_gradients"], True)
            zero = ds["zero_optimization"]
            self.assertEqual(zero["stage"], 2)
            self.assertIs(zero["reduce_scatter"], False)
            self.assertIs(zero["overlap_comm"], False)
            self.assertEqual(zero["reduce_bucket_size"], 256000000)

    def test_prefetch_sorted_first_and_skip(self):
        prefetch = helper_namespace()["prefetch_microbatches"]
        def fetch(i):
            batch = {"captions": [i], "pixel_values": np.empty((1, 3, 1, 16, 16))}
            return batch, (0, i), .1, .05

        def tokenize(captions, cursor):
            length = [9, 2, 2, 4][cursor[1]]
            return SimpleNamespace(attention_mask=torch.ones(1, length)), [False]

        requests, plan, first = prefetch(fetch, 4, True, tokenize)
        self.assertEqual([r[1][1] for r in requests], [0, 1, 2, 3])
        self.assertEqual([p.source_index for p in plan], [1, 2, 3, 0])
        self.assertIs(first[0], requests[1][0])
        self.assertEqual(first[1], (0, 1))
        self.assertTrue(all(p.inputs is None for p in plan))
        for fail_at in (0, 2):
            requests, plan, first = prefetch(
                lambda i: (None, (0, i), .1, .05) if i == fail_at else fetch(i), 4, True, self.fail)
            self.assertEqual(len(requests), fail_at + 1)
            self.assertIsNone(requests[-1][0])
            self.assertIsNone(plan)
            self.assertIsNone(first)

    def test_stable_whole_microbatches_preserve_draw_order(self):
        ns = helper_namespace()
        window = [({"pixel_values": np.empty((4, 3, 1, h, 256)), "captions": [i] * 4}, (2, i))
                  for i, h in enumerate((256, 128, 128, 192))]
        cached = (torch.zeros(4, 7, 1), None, None)
        drawn = []

        def tokenize(captions, cursor):
            self.assertNotEqual(cursor, (2, 0))
            return SimpleNamespace(attention_mask=torch.ones(4, 8)), [False] * 4

        def prepare(batch):
            drawn.append(batch["captions"][0])
            return torch.randn(4), torch.rand(4), torch.randn(4)

        torch.manual_seed(33)
        plan = ns["order_microbatches"](window, cached, tokenize, prepare)
        self.assertEqual(drawn, [0, 1, 2, 3])
        self.assertEqual([x.cursor[1] for x in plan], [1, 2, 3, 0])
        self.assertIs(plan[-1].cached, cached)
        torch.manual_seed(33)
        for entry, (batch, cursor) in zip(sorted(plan, key=lambda x: x.cursor), window):
            self.assertIs(entry.batch, batch)
            torch.testing.assert_close(entry.inputs, prepare(batch))

    def ready_resume_fixture(self, enabled=True):
        ns = helper_namespace()
        sampler = FixedSampler(5)
        cursor = {"version": 2, "stream_kind": "ready_first", "epoch": 3,
                  "batch_offset": 1, "consumed_ranges": [[2, 4]], "future_epochs": [],
                  "sampler_signature": ns["sampler_signature"](sampler), "epoch_length": 5}
        saved = {"version": 2, "stream_kind": "ready_first_distributed",
                 "world_size": 1, "rank_cursors": [cursor]}
        engine = SimpleNamespace(giga_data_cursor=saved, giga_ready_pipeline_enabled=enabled)
        return ns, sampler, engine, cursor

    def test_ready_resume_uses_actual_rank_frontier_and_consumed_ranges(self):
        ns, sampler, engine, cursor = self.ready_resume_fixture()
        actual = ns["restore_data_cursor"](engine, sampler, 0, 2, logging.getLogger("test"))
        self.assertEqual(actual, (3, 1))
        self.assertEqual(engine.giga_ready_resume_state["consumed_ranges"], [[2, 4]])
        self.assertIs(engine.giga_ready_resume_state, cursor)

    def test_ready_resume_disabled_is_explicitly_approximate(self):
        ns, sampler, engine, _ = self.ready_resume_fixture(False)
        with self.assertLogs(level="WARNING"):
            actual = ns["restore_data_cursor"](engine, sampler, 3, 2, logging.getLogger("test"))
        self.assertEqual(actual, (1, 1))
        self.assertFalse(hasattr(engine, "giga_ready_resume_state"))

    def test_ready_resume_rejects_corrupt_metadata(self):
        ns, sampler, engine, cursor = self.ready_resume_fixture()
        cursor["batch_offset"] = -1
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            ns["restore_data_cursor"](engine, sampler, 0, 2, logging.getLogger("test"))

    def test_worker_timeout_rebuilds_and_keeps_cursor(self):
        ns = helper_namespace()
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "child.pid"
            stream = ns["TrainingDataStream"](BlockingDataset(str(pid_file)), FixedSampler(5),
                     {"num_workers": 1, "dataloader_timeout_seconds": 1.0}, logging.getLogger("test"))
            old_worker = stream.iterator._workers[0].pid
            try:
                with self.assertRaisesRegex(RuntimeError, "DataLoader timed out"):
                    stream.next_batch()
                self.assertTrue(pid_file.exists())
                child_pid = int(pid_file.read_text())
                started = time.monotonic()
                stream.restart()
                self.assertLess(time.monotonic() - started, 10)
                self.assertNotEqual(old_worker, stream.iterator._workers[0].pid)
                self.assertFalse(psutil.pid_exists(old_worker))
                self.assertTrue(not psutil.pid_exists(child_pid) or psutil.Process(child_pid).status() == psutil.STATUS_ZOMBIE)
                self.assertEqual(stream.next_batch(), [1])
                self.assertEqual(stream.batch_offset, 2)
            finally:
                stream.close()

    def test_restart_and_epoch_boundary_without_workers(self):
        ns = helper_namespace()
        stream = ns["TrainingDataStream"](list(range(3)), FixedSampler(3), {"num_workers": 0}, logging.getLogger("test"))
        try:
            self.assertEqual(stream.next_batch(), [0])
            stream.restart()
            self.assertEqual(stream.next_batch(), [1])
            self.assertEqual(stream.next_batch(), [2])
            self.assertEqual(stream.next_batch(), [0])
            self.assertEqual(stream.epoch, 1)
        finally:
            stream.close()

    def test_remote_rank_timeout_rebuilds_healthy_rank(self):
        def reduce(flag, **kwargs):
            if flag.item() == 0 and not getattr(reduce, "seen", False):
                flag.fill_(2)
                reduce.seen = True
        ns = helper_namespace(SimpleNamespace(all_reduce=reduce, ReduceOp=SimpleNamespace(MAX=None), is_available=lambda: False))
        stream = SimpleNamespace(next_batch=lambda: {"ok": True}, restart=Mock())
        self.assertIsNone(ns["next_training_batch"](stream, "cpu", logging.getLogger("test"), 1, 0))
        stream.restart.assert_called_once()

    def test_sample_count_round_trip(self):
        ns = helper_namespace()
        module = torch.nn.Linear(1, 1)
        module.semantic_metadata = lambda: {"test": True}
        engine = SimpleNamespace(module=module, giga_samples_seen=123,
                                 giga_data_cursor={"epoch": 2, "batch_offset": 3, "sampler_signature": "test"},
                                 optimizer=SimpleNamespace(refresh_fp32_params=Mock()))
        def load(model, state, metadata):
            model.load_state_dict(state)
            return len(state), 0, 0
        ns["load_compatible_state_dict"] = load
        with tempfile.TemporaryDirectory() as tmp:
            ns["save_pure_weights"](engine, Path(tmp), 4)
            engine.giga_samples_seen = 0
            self.assertEqual(ns["load_pure_weights"](engine, Path(tmp)), 4)
            self.assertEqual(engine.giga_samples_seen, 123)
            self.assertEqual(engine.giga_data_cursor["epoch"], 2)
            engine.optimizer.refresh_fp32_params.assert_called_once()
            self.assertEqual(ns["_read_checkpoint_metadata"](Path(tmp)/"checkpoints/weights/latest.pt")["samples_seen"], 123)

    def test_atomic_failure_preserves_published_file(self):
        ns = helper_namespace()
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)/"step-00000004.safetensors"
            target.write_bytes(b"previous-complete-checkpoint")
            def interrupted(path):
                path.write_bytes(b"partial")
                raise OSError("injected full disk")
            with self.assertRaises(OSError): ns["atomic_write"](target, interrupted)
            self.assertEqual(target.read_bytes(), b"previous-complete-checkpoint")
            self.assertEqual(list(Path(tmp).glob(".*.tmp")), [])

    def test_corrupt_latest_falls_back_and_explicit_file_fails(self):
        from safetensors.torch import save_file
        ns = helper_namespace()
        model = torch.nn.Linear(1, 1)
        engine = SimpleNamespace(module=model, optimizer=SimpleNamespace(refresh_fp32_params=Mock()))
        ns["load_compatible_state_dict"] = lambda m, state, meta: (m.load_state_dict(state) and (2, 0, 0))
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)/"checkpoints/weights"
            directory.mkdir(parents=True)
            good = directory/"step-00000004.safetensors"
            save_file(model.state_dict(), str(good))
            bad = directory/"step-00000005.safetensors"
            bad.write_bytes(b"partial")
            (directory/".step-00000006.safetensors.incomplete.tmp").write_bytes(b"partial")
            self.assertEqual(ns["load_pure_weights"](engine, Path(tmp)), 4)
            with self.assertRaises(RuntimeError): ns["load_pure_weights"](engine, Path(tmp), str(bad))
            good.unlink()
            with self.assertRaises(RuntimeError): ns["load_pure_weights"](engine, Path(tmp))

    def test_torch_sidecar_rejects_mixed_publication(self):
        ns = helper_namespace()
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)/"step-00000004.pt"
            ns["save_torch_weights"]({"x":torch.ones(1)}, target, {"step":4, "samples_seen":12})
            self.assertEqual(ns["_read_checkpoint_metadata"](target)["samples_seen"], 12)
            target.write_bytes(b"incomplete-new-file")
            with self.assertRaises(ValueError): ns["_read_checkpoint_metadata"](target)

    def test_cursor_keeps_skips_and_replays_pending_validation(self):
        ns = helper_namespace()
        stream = ns["TrainingDataStream"](list(range(5)), FixedSampler(5), {"num_workers":0}, logging.getLogger("test"))
        self.assertEqual(stream.next_batch(), [0])
        self.assertEqual(stream.next_batch(), [1])  # a consumed but globally skipped slot
        self.assertEqual(stream.next_batch(), [2])
        saved = stream.state_dict()
        engine = SimpleNamespace(giga_data_cursor=saved)
        sampler = FixedSampler(5)
        self.assertEqual(ns["restore_data_cursor"](engine, sampler, 1, 2, logging.getLogger("test")), (0,3))
        stream.next_batch()  # pending validation sample must be replayed after resume
        engine.giga_data_cursor = stream.state_dict(pending_batch=True)
        epoch, offset = ns["restore_data_cursor"](engine, sampler, 1, 2, logging.getLogger("test"))
        resumed = ns["TrainingDataStream"](list(range(5)),sampler,{"num_workers":0},logging.getLogger("test"),epoch,offset)
        try:
            self.assertEqual(resumed.next_batch(), [3])
        finally:
            resumed.close(); stream.close()
        self.assertEqual(ns["restore_data_cursor"](engine, FixedSampler(6),1,2,logging.getLogger("test")),(0,2))

    def test_fixed_validation_repeats_pixels_across_steps(self):
        from PIL import Image

        ns = helper_namespace()
        class Module(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.zeros(()))
            def forward(self, x, *args):
                return x * self.scale
            def set_moe_metrics_collector(self, value): pass
            def set_moe_denoising_step(self, value): pass
        class Engine(torch.nn.Module):
            def __init__(self): super().__init__(); self.module=Module()
            zero_stage = 1
            def zero_optimization_stage(self): return self.zero_stage
        class Tokens:
            attention_mask=torch.ones(2,2,dtype=torch.bool)
            def to(self, device): return self
        tokenizer=SimpleNamespace(eos_token="END")
        class Tokenizer:
            eos_token="END"
            def __call__(self,*args,**kwargs): return Tokens()
        ns.update(chat_format_prompts=lambda t,p,c,enable_thinking=True:p,
                  encode_text=lambda e,i,l:torch.zeros(2,2,4), wandb=SimpleNamespace(), swanlab=SimpleNamespace())
        vae=SimpleNamespace(dtype=torch.float32,config=SimpleNamespace(scale_factor_spatial=16,z_dim=1,latents_mean=[0.],latents_std=[1.]),
             decode=lambda z:SimpleNamespace(sample=torch.nn.functional.interpolate(z[:,:,0].repeat(1,3,1,1),scale_factor=16,mode="nearest").unsqueeze(2)))
        chinese = '牌匾写着「今日营业」<示例> & OPEN'
        cfg={"components":{"text_encoder":{}},"scheduler":{"shift":3},"validation":{"num_inference_steps":2,
             "fixed":{"enabled":True,"seed":42,"image_size":[32,32],"prompts":[{"id":"count","prompt":"three apples"},{"id":"text","prompt":chinese}]}}}
        plan=ns["fixed_validation_plan"](cfg)
        self.assertEqual([p["seed"] for p in plan],[42,43])
        engine=Engine()
        with tempfile.TemporaryDirectory() as tmp:
            rng=torch.random.get_rng_state().clone()
            for step, stage in [(100, 1), (200, 2)]:
                engine.zero_stage = stage
                ns["run_fixed_validation"](engine,vae,Tokenizer(),None,"cpu",torch.float32,step,0,cfg,Path(tmp),logging.getLogger("test"),None)
            torch.testing.assert_close(torch.random.get_rng_state(),rng)
            for case in ["count","text"]:
                a=Path(tmp)/"validation_fixed/step-00000100"/f"{case}.png"
                b=Path(tmp)/"validation_fixed/step-00000200"/f"{case}.png"
                self.assertTrue(a.is_file())
                self.assertEqual(a.read_bytes(),b.read_bytes())
                meta=json.loads(b.with_suffix(".json").read_text())
                self.assertEqual(meta["group"],"fixed")
                self.assertEqual(meta["grid_row_offsets"], [0])
                with Image.open(b) as image:
                    self.assertEqual(image.size, (32, 32))
            preview = b.parent / "preview"
            page = (preview / "index.html").read_text(encoding="utf-8")
            self.assertIn('charset="utf-8"', page)
            self.assertIn("今日营业」&lt;示例&gt; &amp; OPEN", page)
            self.assertIn('src="images/text.png"', page)
            self.assertEqual((preview / "images" / "text.png").read_bytes(), b.read_bytes())
            self.assertIn(chinese, (preview / "prompts" / "text.txt").read_text(encoding="utf-8"))
            self.assertIn("step-00000200/preview/index.html",
                          (b.parent.parent / "index.html").read_text(encoding="utf-8"))
            self.assertTrue(engine.training)
            engine.zero_stage = 3
            with self.assertRaisesRegex(ValueError, "replicated model weights"):
                ns["run_fixed_validation"](engine, vae, Tokenizer(), None, "cpu", torch.float32,
                                           1, 0, cfg, Path(tmp), logging.getLogger("test"), None)

    def test_validation_preview_backfills_a_legacy_rank_grid(self):
        from PIL import Image
        from optimizations.validation_preview import write_step_preview

        with tempfile.TemporaryDirectory() as tmp:
            step_dir = Path(tmp) / "validation" / "step-00000005"
            step_dir.mkdir(parents=True)
            Image.new("RGB", (72, 152)).save(step_dir / "rank0.png")
            raw = ["书山有路", "学海无涯"]
            formatted = [f"训练模板 {prompt}" for prompt in raw]
            (step_dir / "rank0.json").write_text(json.dumps(
                {"pixel_size": [32, 32], "prompts": formatted, "raw_prompts": raw},
                ensure_ascii=False), encoding="utf-8")
            page = write_step_preview(step_dir)
            html = page.read_text(encoding="utf-8")
            self.assertIn('top:-131.250000%', html)
            self.assertIn('top:-375.000000%', html)
            self.assertEqual(html.count('src="images/rank0.png"'), 2)
            self.assertNotIn("训练模板", html)
            self.assertEqual((page.parent / "prompts" / "rank0.txt").read_text(encoding="utf-8"),
                             "1. 书山有路\n\n2. 学海无涯\n")


def run_deepspeed_loop():
    import deepspeed
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(1)
    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
    device = torch.device("cuda", local_rank)
    ns = helper_namespace(dist)

    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.1, device=device, dtype=torch.bfloat16))
        def forward(self, x, timestep, text, mask):
            return x * self.weight
        def semantic_metadata(self):
            return {"test": True}

    class TokenBatch:
        def __init__(self, n): self.attention_mask = torch.ones(n, 2, dtype=torch.bool, device=device)
        def to(self, device): return self

    class ToyStream:
        epoch = 0
        @property
        def batch_offset(self): return self.attempts
        def __init__(self): self.attempts = 0
        def state_dict(self, pending_batch=False):
            return {"epoch":0,"batch_offset":self.attempts-int(pending_batch),"sampler_signature":"test"}
        def next_batch(self):
            sizes = [2, 2, 1, 2, 1, 2, 1, 2, 1]
            i = self.attempts
            self.attempts += 1
            if i == 1 and rank == 0:
                raise DataError("injected bad data")
            n = sizes[i]
            return {"pixel_values": np.ones((n, 1, 1, 1, 1), np.float32), "captions": ["test"] * n}

    model = ToyModel()
    optimizer = ns["build_optimizer"](model, {"learning_rate": 0.01, "muon": {"enabled": False},
                                            "adam": {"enabled": True, "weight_decay": 0.005}})
    ds_cfg = {"train_micro_batch_size_per_gpu": 1, "gradient_accumulation_steps": 2,
              "train_batch_size": 2 * dist.get_world_size(), "zero_allow_untested_optimizer": True,
              "bf16": {"enabled": True}, "zero_optimization": {"stage": 1}, "steps_per_print": 10000}
    engine, ds_optimizer, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=ds_cfg)
    locations = [tempfile.mkdtemp(prefix="giga-checkpoint-test-") if rank == 0 else None]
    dist.broadcast_object_list(locations, src=0)
    directory = Path(locations[0])
    if rank == 0:
        from safetensors.torch import save_file
        for n in [4, 5]:
            save_file({"weight": model.weight.detach().cpu()}, str(directory/f"step-{n:08d}.safetensors"),
                      metadata={"samples_seen":"123", "step":str(n)})
    dist.barrier()
    original_metadata = ns["_read_checkpoint_metadata"]
    def rank_specific_read(path):
        if rank == 1 and path.name == "step-00000005.safetensors":
            raise OSError("injected rank-local storage failure")
        return original_metadata(path)
    def load_model(module, state, metadata):
        module.load_state_dict(state)
        return 1, 0, 0
    ns["load_compatible_state_dict"] = load_model
    with patch.dict(ns, {"_read_checkpoint_metadata":rank_specific_read}):
        restored = ns["load_pure_weights"](engine, directory, str(directory))
    assert restored == (4 if dist.get_world_size() > 1 else 5), restored
    assert engine.giga_samples_seen == 123
    dist.barrier()
    if rank == 0:
        __import__("shutil").rmtree(directory)
        print("PASS checkpoint fallback: every rank selected the same readable snapshot",flush=True)
    engine.module.patch_size = (1, 1, 1)
    engine.save_checkpoint = Mock()
    payloads, lr_steps = [], []
    actual_set_lr = ns["set_lr"]
    def tracked_lr(*args):
        lr_steps.append(args[2])
        return actual_set_lr(*args)
    ns["set_lr"] = tracked_lr
    cfg = {"training": {"learning_rate": 0.01, "lr_warmup_steps": 2, "total_steps": 4,
                        "cfg_dropout": 0, "checkpointing_steps": 1000},
           "scheduler": {"shift": 3}, "validation": {"enabled": False}}
    stream = ToyStream()
    from optimizations.mhc_monitoring import TrainingMonitor
    from optimizations.sigma_monitoring import SigmaMonitor
    from optimizations.timestep_sampling import TrainingSigmaSampler
    ns["sigma_sampler"] = TrainingSigmaSampler(cfg["scheduler"])
    ns["sigma_monitor"] = SigmaMonitor(cfg, device)
    ns.update(monitor=TrainingMonitor(cfg, device, engine.module, mhc_enabled=False),
              engine=engine, ds_optimizer=ds_optimizer, client_optimizer=optimizer, tar_usage=None,
              cfg=cfg, device=device, dtype=torch.bfloat16, rank=rank, step=0, max_steps=4,
              grad_accum=2, SIGMA_BUCKETS=10, samples_seen=0, pending_batch=None,
              consecutive_batch_skips=0, max_consecutive_batch_skips=4, data_stream=stream,
              vae=SimpleNamespace(encode=lambda pixels: SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda: pixels))),
              latents_mean=0., latents_std_inv=1., text_encoder=None,
              tokenizer=lambda prompts, **kwargs: TokenBatch(len(prompts)), tc={},
              chat_format_prompts=lambda tokenizer, prompts, flag, enable_thinking=True: prompts,
              encode_text=lambda encoder, inputs, layer: torch.zeros(inputs.attention_mask.shape[0], 2, 4, device=device),
              progress=SimpleNamespace(update=lambda *a: None, set_postfix=lambda **k: None),
              log_every=1, logger=logging.getLogger("test"), wandb_run=None, swanlab_run=True,
              swanlab=SimpleNamespace(log=lambda data, step: payloads.append((step, data))),
              sigma_bucket_ema=[float("nan")]*10, math=__import__("math"), hashlib=__import__("hashlib"),
              checkpoint_dir=Path("/tmp/unused_stage1_regression"), output_dir=Path("/tmp/unused_stage1_regression"),
              save_pure_weights=lambda *a: None, prune_state_checkpoints=lambda *a: None)
    main = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    loop = next(n for n in main.body if isinstance(n, ast.While))
    with patch.object(torch, "rand", side_effect=lambda *shape, **kw: torch.full(shape, 0.5, **kw)):
        helpers = [node for node in main.body if isinstance(node, ast.FunctionDef)
                   and node.name in {"fetch_microbatch", "encode_captions", "tokenize_captions",
                                     "encode_pixels", "diffusion_draws", "prepare_microbatch"}]
        from collections import deque
        from optimizations.data_cursor_start import stamp_data_origin
        from optimizations.data_step_info import DataStepInfo, data_supply_metrics, log_training_step
        ns.update(ema=None, mix=None, lookahead=None, text_stream=None, throughput_window=deque(),
                  data_step_info=DataStepInfo({}, rank, ns["logger"], stream),
                  stamp_data_origin=stamp_data_origin, data_supply_metrics=data_supply_metrics,
                  log_training_step=log_training_step, display_step_panel=None, console_color=False)
        exec(compile(ast.Module(body=[*helpers, loop], type_ignores=[]), str(SOURCE), "exec"), ns)
    assert engine.global_steps == 4, engine.global_steps
    assert engine.micro_steps == 8, engine.micro_steps
    assert ns["step"] == 4
    assert stream.attempts == 9
    assert ns["samples_seen"] == 12 * dist.get_world_size()
    assert lr_steps == [1, 2, 3, 4], lr_steps
    assert torch.isfinite(model.weight).all()
    assert engine.save_checkpoint.call_args.kwargs["client_state"]["samples_seen"] == ns["samples_seen"]
    assert engine.save_checkpoint.call_args.kwargs["client_state"]["data_cursor"]["batch_offset"] == 9
    if rank == 0:
        assert [s for s, _ in payloads] == [1, 2, 3, 4]
        assert [p["train/samples"] for _, p in payloads] == [3 * dist.get_world_size() * i for i in range(1, 5)]
        assert all(abs(p["train/sigma_mean"] - 0.75) < 1e-6 for _, p in payloads)
        print("PASS real training loop with production AdamW wrapper: 4 updates / 8 valid micro-batches; one globally skipped bad batch; mixed-batch samples and sigma correct", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    if "--deepspeed" in sys.argv:
        run_deepspeed_loop()
    else:
        unittest.main()
