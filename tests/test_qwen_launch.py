"""CPU checks for Qwen prefetch submission and graph warmup."""
from contextlib import nullcontext
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch

import torch

from models.reference_gdn_graph import ReferenceGDNGraphCache
from optimizations.qwen_launch import QwenLauncher


class QwenLaunchTests(unittest.TestCase):
    def test_cold_capture_stays_inline(self):
        cache = ReferenceGDNGraphCache()
        encoder = SimpleNamespace(_giga_reference_graph_cache=cache)
        launcher = QwenLauncher(0, None, encoder, None)
        self.addCleanup(launcher.close)
        tokens = (SimpleNamespace(attention_mask=torch.ones(4, 127)), [])
        self.assertFalse(launcher.can_submit(None))
        self.assertFalse(launcher.can_submit(tokens))
        cache.graphs[(0, (4, 32, 2, 64, 64), (), torch.float32)] = object()
        self.assertTrue(launcher.can_submit(tokens))
        tokens[0].attention_mask = torch.ones(4, 129)
        self.assertFalse(launcher.can_submit(tokens))
        tokens[0].attention_mask = torch.ones(1, 127)
        self.assertFalse(launcher.can_submit(tokens))

    def test_overlap_and_worker_exception(self):
        started, release = threading.Event(), threading.Event()

        def encode(captions, cursor, tokens):
            self.assertFalse(torch.is_grad_enabled())
            started.set()
            self.assertTrue(release.wait(5))
            raise RuntimeError("encoder failed")

        launcher = QwenLauncher(3, "aux", None, encode)
        with patch.object(torch.cuda, "device", return_value=nullcontext()) as device, \
             patch.object(torch.cuda, "stream", return_value=nullcontext()) as stream:
            try:
                future = launcher.submit(["test"], (0, 1), ("tokens", []))
                self.assertTrue(started.wait(5))
                self.assertFalse(future.done())
                release.set()
                with self.assertRaisesRegex(RuntimeError, "encoder failed"):
                    future.result(timeout=5)
            finally:
                release.set()
                launcher.close()
            device.assert_called_once_with(3)
            stream.assert_called_once_with("aux")


if __name__ == "__main__":
    unittest.main()
