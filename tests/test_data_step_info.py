import ast
from collections import deque
import hashlib
from contextlib import redirect_stderr
import io
import json
import logging
import os
from pathlib import Path
import queue
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from optimizations.data_step_info import (
 DataStepInfo, data_console_color, data_supply_metrics, format_data_panel, log_training_step,
)
class DataInfo(unittest.TestCase):
 def stream(self):
  self.download={};self.stats={'reserved_bytes':2**20,'ready_blocks':1,'pending_batches':2}
  pref=NS(stats=self.download,limit=4*2**20,active=None)
  return NS(optional_bos=True,_bos_queue=queue.Queue(2),_bos_pending=None,_bos_error=None,
            _pfs_remaining=10,_bos_remaining=20,_pfs_stream=NS(_warm_buffer=[1],iterator=NS(_tasks_outstanding=4)),
            _bos_stream=NS(_dispatcher=NS(stats=self.stats,prefetcher=pref)))
 def test_real_window_counts_and_buffer(self):
  s=self.stream();s._bos_queue.put('decoded');logger=Mock();timer=iter([10.,12.]);info=DataStepInfo({'enabled':True},3,logger,s,lambda:next(timer));info.begin()
  self.download['completed_block_bytes']=2*2**20
  batch={'pixel_values':[1,2,3],'image_paths':['tar://p/s/512:1048576','bostar://b/s/512:1048576','bostar://b/s/512:1048576']}
  # Two captions share one image; both must count as training samples.
  out=info.end(5, info.measure_window([(batch,None)]))
  self.assertEqual(out['pfs_samples_s'],.5);self.assertEqual(out['bos_samples_s'],1.)
  self.assertEqual(out['bos_logical_mib_s'],1.);self.assertEqual(out['bos_cache_fill_mib_s'],1.)
  self.assertEqual(out['bos_decoded_queue_batches'],1);self.assertEqual(out['bos_cache_capacity_mib'],4.)
  self.assertIsNone(out['pfs_worker_queue_batches_approx']);self.assertEqual(out['rank'],3)
  self.assertIn('DATA_IO',logger.info.call_args.args[0])
 def test_disabled_does_not_read_queue_or_clock(self):
  info=DataStepInfo({'enabled':False},0,Mock(),object(),Mock(side_effect=AssertionError('clock touched')))
  info.begin();self.assertIsNone(info.end(1, info.measure_window([])))
 def test_fault_and_unsupported_byte_paths_are_explicit(self):
  s=self.stream();s._bos_error='PrefetchFailure';logger=Mock();timer=iter([0.,2.])
  i=DataStepInfo({'enabled':True},0,logger,s,lambda:next(timer));i.begin()
  out=i.end(1, i.measure_window([({'pixel_values':[1,2],'image_paths':['lmdb://x/y/1:0',None]},None)]))
  self.assertIsNone(out['pfs_logical_mib_s']);self.assertEqual(out['unknown_source_samples'],1)
  self.assertEqual(out['bos_background_error'],'PrefetchFailure')
 def test_every_step_independent_of_other_monitoring(self):
  s=self.stream();logger=Mock();clock=iter([0.,1.,2.,3.]);i=DataStepInfo({'enabled':True},0,logger,s,lambda:next(clock))
  for step in [1,2]:i.begin();i.end(step, i.measure_window([]))
  self.assertEqual(sum(c.args[0].startswith('DATA_IO step') for c in logger.info.call_args_list),2)

 def test_slow_step_reports_fetch_and_phases_without_gpu_wait(self):
  logger=Mock();clock=iter([10.,17.]);info=DataStepInfo({'enabled':True},3,logger,self.stream(),lambda:next(clock))
  info.begin()
  info.record_fetch(1.5, .25)
  with info.phase('dit_forward'):
   pass
  pending=Mock()
  pending.query.return_value=False
  info._phase_events.append(('backward', Mock(), pending))
  info.end(42, info.measure_window([]))
  self.assertTrue(logger.info.call_args.args[0].startswith('SLOW_STEP'))
  import json
  out=json.loads(logger.info.call_args.args[-1])
  self.assertEqual(out['fetch_read_s'], .25)
  self.assertEqual(out['fetch_sync_s'], 1.25)
  self.assertIn('dit_forward', out['cpu_ms'])
  self.assertEqual(out['gpu_events_pending'], {'backward': 1})
  pending.synchronize.assert_not_called()

 def test_master_panel_and_file_only_telemetry(self):
  source = Path(__file__).resolve().parents[1] / "scripts/train/train_giga_exp.py"
  tree = ast.parse(source.read_text())
  setup = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "setup_logging")
  scope = dict(logging=logging, os=os, Path=Path)
  exec(compile(ast.Module(body=[setup], type_ignores=[]), str(source), "exec"), scope)
  main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
  loop = next(n for n in main.body if isinstance(n, ast.While) and "step < max_steps" in ast.unparse(n.test))
  display_update = next(n for n in loop.body if isinstance(n, ast.If) and "throughput_window.append" in ast.unparse(n))
  sigma_log = next(n for n in loop.body if isinstance(n, ast.If) and "sigma_diagnostics step" in ast.unparse(n))
  log_update = next(n for n in loop.body if isinstance(n, ast.If) and "step % log_every" in ast.unparse(n.test))
  progress_init = next(n for n in main.body if isinstance(n, ast.If) and
                       "tqdm(total=max_steps" in ast.unparse(n))
  display_code = compile(ast.Module(body=[progress_init, sigma_log, display_update, *log_update.body[:2]], type_ignores=[]),
                         str(source), "exec")
  sigma_payload = {
   "diagnostics/window_updates": 100, "diagnostics/samples": 12800., "diagnostics/nonfinite_samples": 0.,
   "diagnostics/all/sigma_0.0-0.1/samples": 467., "diagnostics/all/sigma_0.0-0.1/loss_mean": .800519,
   "diagnostics/all/sigma_0.0-0.1/loss_std": .161231,
   "diagnostics/all/sigma_0.1-0.2/samples": 0.,
   "diagnostics/output/sigma_0.0-0.1/latent_variance": 42.,
  }
  with tempfile.TemporaryDirectory() as raw_dir, patch.dict(os.environ, {"GIGA_RUN_LOG_DIR": raw_dir}):
   for rank in (0, 7, 8):
    buf = io.StringIO()
    with redirect_stderr(buf):
     logger = scope["setup_logging"](Path(raw_dir), rank)
     clock = iter([10., 16.]).__next__
     stream = self.stream()
     info = DataStepInfo({"enabled": True}, rank, logger, stream, clock)
     info.begin()
     stream._bos_queue.put("decoded")
     window_io = info.measure_window([])
     totals = info.reduction_input(window_io)
     totals.update(step_pfs_samples=88, step_bos_samples=40, bos_logical_mib=18.,
                   bos_decoded_queue_batches=9, bos_decoded_queue_capacity=16)
     step_data = info.end(38126, window_io, global_totals=totals)
     tqdm_mock = Mock()
     exec(display_code, dict(
      rank=rank, logger=logger, data_step_info=info, step_data=step_data, progress=None, tqdm=tqdm_mock,
      step=38126, max_steps=6944912, samples_seen=476, throughput_window=deque([(10., 128)]),
      time=NS(perf_counter=lambda: 20.), loss_value=.193906, lr_now=8e-5, sigma_mean=.68879,
      console_color=rank == 0, display_step_panel=lambda text: print(text, file=buf),
      format_data_panel=format_data_panel, log_training_step=log_training_step,
      sigma_payload=sigma_payload, json=json,
      last_captions=["fixture"], hashlib=hashlib,
     ))
     tqdm_mock.assert_not_called()
     for handler in list(logger.handlers):
      logger.removeHandler(handler)
      handler.close()

    stdout = buf.getvalue()
    self.assertNotIn("DATA_IO step=", stdout)
    self.assertNotIn("sigma_diagnostics step=", stdout)
    self.assertNotIn("latent_variance", stdout)
    self.assertNotIn("SLOW_STEP", stdout)
    self.assertNotIn("rank=0 step=38126 loss=", stdout)
    if rank == 0:
     self.assertEqual(stdout.count("🚂 训练进度"), 1)
     self.assertEqual(stdout.count("🧪 Sigma 诊断"), 1)
     self.assertIn("最近 100 步 · 12,800 样本", stdout)
     self.assertIn("0.8005 ± 0.1612", stdout)
     self.assertRegex(stdout, r"0.1–0.2 +0 +—")
     self.assertIn("38,126/6,944,912", stdout)
     self.assertIn("0.55%", stdout)
     self.assertIn("34.8 样本/s", stdout)
     self.assertIn("0.193906", stdout)
     self.assertIn("PFS 88", stdout)
     self.assertIn("BOS 40", stdout)
     self.assertIn("BOS · 全局", stdout)
     self.assertIn("40 样本 · 6.67 样本/s · 3.00 MiB/s", stdout)
     self.assertIn("全程已训练 476", stdout)
     self.assertIn("███░░░ 9/16", stdout)
     self.assertIn("\x1b[1;36m", stdout)
    else:
     self.assertEqual(stdout, "")

    name = "train.log" if rank == 0 else f"train_rank{rank}.log"
    file_log = (Path(raw_dir) / name).read_text()
    self.assertIn(f"DATA_IO step=38126 rank={rank}", file_log)
    self.assertIn(f"SLOW_STEP step=38126 rank={rank}", file_log)
    self.assertIn(f"rank={rank} step=38126 loss=0.193906 data=", file_log)
    self.assertNotIn("\x1b[", file_log)
    if rank == 0:
     self.assertIn("sigma_diagnostics step=38126 metrics=", file_log)
     self.assertIn("latent_variance", file_log)

 def test_terminal_color_modes(self):
  stream = Mock()
  stream.isatty.return_value = False
  with patch.dict(os.environ, {}, clear=True):
   self.assertFalse(data_console_color(stream))
   with patch.dict(os.environ, {"GIGA_DATA_COLOR": "always"}):
    self.assertTrue(data_console_color(stream))
    with patch.dict(os.environ, {"NO_COLOR": ""}):
     self.assertFalse(data_console_color(stream))
   stream.isatty.return_value = True
   self.assertTrue(data_console_color(stream))
   with patch.dict(os.environ, {"GIGA_DATA_COLOR": "never"}):
    self.assertFalse(data_console_color(stream))

 def test_global_source_counts_and_run_total_exclude_padding_and_keep_rank_scope(self):
  info = DataStepInfo({"enabled": True}, 0, Mock(), self.stream(),
                      iter([10., 12., 20., 22.]).__next__)
  window = [
   ({"pixel_values": [1, 2, 3], "image_paths": ["tar://a/128:100", "bostar://b/256:200"]}, None),
   ({"pixel_values": [4], "_optional_bos_padding": True}, None),
  ]

  info.begin()
  measured = info.measure_window(window)
  totals = info.reduction_input(measured)
  totals.update(step_pfs_samples=12, step_bos_samples=4, step_unknown_samples=1,
                pfs_logical_mib=4, bos_logical_mib=1, pfs_worker_queue_batches_approx=13,
                pfs_worker_queue_batches_approx_unavailable=0, bos_decoded_queue_batches=2,
                bos_decoded_queue_capacity=16)
  out = info.end(9, measured, global_totals=totals)
  self.assertEqual((out["pfs_samples"], out["bos_samples"], out["unknown_source_samples"]), (1, 1, 1))
  self.assertEqual(out["bos_tail_padding_batches"], 1)
  self.assertEqual(out["global_step_pfs_samples"], 12)
  self.assertEqual(out["global_run_bos_samples"], 4)
  self.assertEqual(out["global_pfs_samples_s"], 6.)
  self.assertEqual(out["global_pfs_logical_mib_s"], 2.)
  self.assertEqual(out["global_bos_logical_mib_s"], .5)
  self.assertEqual(out["global_bos_decoded_queue_batches"], 2)
  self.assertEqual(out["global_pfs_worker_queue_batches_approx"], 13)

  info.begin()
  empty = info.measure_window([])
  totals = info.reduction_input(empty)
  totals.update(step_pfs_samples=16, pfs_unknown_size=1, pfs_worker_queue_batches_approx=13)
  out = info.end(10, empty, global_totals=totals)
  self.assertEqual(out["global_step_bos_samples"], 0)
  self.assertEqual(out["global_run_pfs_samples"], 28)
  self.assertEqual(out["global_run_bos_samples"], 4)
  panel = format_data_panel(out, total=30, loss=.2, lr=.001, sigma_mean=.5, samples_per_s=None, samples_seen=12345)
  self.assertIsNone(out["global_pfs_worker_queue_batches_approx"])
  self.assertIn("PFS · 全局  16 样本 · 8.00 样本/s · — MiB/s", panel)
  self.assertIn("BOS · 全局  0 样本 · 0.00 样本/s · 0.00 MiB/s", panel)
  self.assertIn("本次启动累计  PFS 28 · BOS 4 · 来源未知 1 样本", panel)

 def test_swanlab_logs_data_supply_on_existing_training_update(self):
  source = Path(__file__).resolve().parents[1] / "scripts/train/train_giga_exp.py"
  tree = ast.parse(source.read_text())
  main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
  loop = next(n for n in main.body if isinstance(n, ast.While) and "step < max_steps" in ast.unparse(n.test))
  log_update = next(n for n in loop.body if isinstance(n, ast.If) and "step % log_every" in ast.unparse(n.test))
  rank_zero_log = next(n for n in log_update.body if isinstance(n, ast.If) and
                       ast.unparse(n.test) == "rank == 0 and (wandb_run or swanlab_run)")
  swanlab_log = next(n for n in rank_zero_log.body if isinstance(n, ast.If) and ast.unparse(n.test) == "swanlab_run")
  code = compile(ast.Module(body=[swanlab_log], type_ignores=[]), str(source), "exec")
  swanlab, run, safe_log = object(), object(), Mock()
  payload = {"train/loss": .259822, "train/samples": 234496}
  state = dict(step=458, update_wall_s=4.48, global_step_pfs_samples=0, global_step_bos_samples=512,
               global_run_pfs_samples=67944, global_run_bos_samples=166552, global_bos_samples_s=114.24,
               global_bos_logical_mib_s=61.8, global_bos_decoded_queue_batches=478,
               global_bos_decoded_queue_capacity=512, global_pfs_worker_queue_batches_approx=None,
               global_pfs_logical_mib_s=float("nan"), bos_cache_fill_mib_s=1.06,
               bos_reserved_mib=21, bos_cache_capacity_mib=2048, bos_samples=16)
  scope = dict(swanlab=swanlab, swanlab_run=run, _safe_log=safe_log, payload=payload,
               data_supply_metrics=data_supply_metrics, step=458, max_steps=1921605)
  exec(code, dict(scope, step_data=state))
  safe_log.assert_called_once_with(swanlab, run, {
   **payload,
   "train/planned_steps": 1921605,
   "train/progress_fraction": 458 / 1921605,
   "data_supply/update_wall_s": 4.48,
   "data_supply/global_step_pfs_samples": 0,
   "data_supply/global_step_bos_samples": 512,
   "data_supply/global_run_pfs_samples": 67944,
   "data_supply/global_run_bos_samples": 166552,
   "data_supply/global_bos_samples_s": 114.24,
   "data_supply/global_bos_logical_mib_s": 61.8,
   "data_supply/global_bos_decoded_queue_batches": 478,
   "data_supply/global_bos_decoded_queue_capacity": 512,
   "data_supply/bos_cache_fill_mib_s_rank0": 1.06,
   "data_supply/bos_reserved_mib_rank0": 21,
   "data_supply/bos_cache_capacity_mib_rank0": 2048,
  }, 458)
  safe_log.reset_mock()
  exec(code, dict(scope, step_data=None))
  safe_log.assert_called_once_with(swanlab, run, payload, 458)

 def test_pfs_only_summary_gets_sigma_without_another_console_write(self):
  logger, display = Mock(), Mock()
  payload = {
   "diagnostics/window_updates": 5, "diagnostics/samples": 2, "diagnostics/nonfinite_samples": 1,
   "diagnostics/all/sigma_0.0-0.1/samples": 2,
  }
  log_training_step(logger, 0, 5, 10, loss=.2, lr=.01, sigma_mean=.3, data_hash="example",
                    samples_per_s=10., display=display, sigma_payload=payload)
  display.assert_called_once()
  panel = display.call_args.args[0]
  self.assertIn("最近 5 步 · 2 样本 · 非有限 1", panel)
  self.assertRegex(panel, r"0.0–0.1 +2 +—")
