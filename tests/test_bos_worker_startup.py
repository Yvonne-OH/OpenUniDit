"""Guard the BOS child bootstrap without changing the trainer environment."""
import os
import queue
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from data.sdk.async_cache import DownloadProcess, _PipeResults
from data.sdk.node_download import _launch, _startup_slots


class Startup(unittest.TestCase):
    def test_only_bos_children_skip_usercustomize(self):
        # Simulate the pod's usercustomize hook without loading Torch.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / 'hook-loaded'
            (root / 'usercustomize.py').write_text(f'open({str(marker)!r}, "w").close()\\n')
            with patch.object(sys, 'path', [tmp, *sys.path]), patch('subprocess.Popen') as popen:
                _launch(root, 32)
                DownloadProcess()._spawn()
                calls = popen.call_args_list
            self.assertEqual(len(calls), 2)
            for call in calls:
                args = call.args[0]
                env = call.kwargs['env']
                self.assertIsNot(env, os.environ)
                self.assertEqual(env['PYTHONNOUSERSITE'], '1')
                self.assertIn(tmp, env['PYTHONPATH'].split(os.pathsep))
                subprocess.run([*args[:args.index('-m')], '-c',
                                'import sys, data.sdk.async_cache; assert sys.flags.no_user_site'],
                               env=env, check=True, timeout=15)
                self.assertFalse(marker.exists())

    def test_cold_limit_does_not_cap_warm_workers(self):
        workers = [DownloadProcess() for _ in range(32)]
        self.assertEqual(_startup_slots(workers, 0), workers[:4])
        self.assertEqual(_startup_slots(workers, 3), workers[:1])
        self.assertEqual(_startup_slots(workers, 4), [])
        workers[-1].process = object()
        self.assertEqual(_startup_slots(workers, 4), workers[-1:])
        for w in workers:
            w.process = object()
        self.assertEqual(_startup_slots(workers, 0), workers)

    def test_ready_releases_startup_slot_without_faking_a_result(self):
        r, w = os.pipe()
        with os.fdopen(r, 'rb') as reader, os.fdopen(w, 'wb', buffering=0) as writer:
            pipe = _PipeResults(reader)
            writer.write(b'BOS_PREFETCH_RE')
            with self.assertRaises(queue.Empty):
                pipe.get_nowait()
            self.assertFalse(pipe.ready)
            writer.write(b'ADY\n')
            with self.assertRaises(queue.Empty):
                pipe.get_nowait()
            self.assertTrue(pipe.ready)
            writer.write(b'BOS_PREFETCH_RESULT [true, null, null]\n')
            self.assertEqual(pipe.get_nowait(), [True, None, None])

    def test_training_config(self):
        path = Path(__file__).resolve().parents[1] / 'configs/stage_1_5b_qwen35_9b_tar.yaml'
        bos = yaml.safe_load(path.read_text())['dataset']['bos_dataset']
        self.assertEqual(bos['sample_deadline_seconds'], 60)
        self.assertLess(bos['retry_budget_seconds'], bos['sample_deadline_seconds'])
        self.assertEqual(bos['async_prefetch']['download_concurrency_per_node'], 48)
