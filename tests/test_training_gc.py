import gc
import logging
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock

from optimizations.training_gc import TrainingGC


class TrainingGCTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(gc.enable if gc.isenabled() else gc.disable)
        gc.enable()
        self.device = SimpleNamespace(type="cpu")

    def test_resume_and_manual_collection(self):
        logger = Mock(spec=logging.Logger)
        policy = TrainingGC(200)
        with self.assertRaisesRegex(RuntimeError, "training error"), ExitStack() as stack:
            stack.callback(policy.close)
            policy.start(2198, 7, logger, self.device)
            self.assertFalse(gc.isenabled())
            for step in range(2199, 2402):
                policy.after_update(step)
            rows = [call.args for call in logger.info.call_args_list]
            self.assertEqual([r[1] for r in rows if r[3] == "after"], [2200, 2400])
            self.assertEqual([r[1] for r in rows if r[3] == "before"], [2200, 2400])
            self.assertEqual([r[1] for r in rows if r[3] == "sample"], list(range(2220, 2400, 20)))
            self.assertTrue(all(r[2] == 7 and not r[5] for r in rows))
            raise RuntimeError("training error")
        self.assertTrue(gc.isenabled())

    def test_disabled_and_original_state(self):
        for val in (-1, True, "200", 1.5):
            with self.assertRaises(ValueError):
                TrainingGC(val)
        for enabled in (True, False):
            (gc.enable if enabled else gc.disable)()
            policy = TrainingGC(0)
            logger = Mock()
            policy.start(0, 0, logger, self.device)
            policy.after_update(200)
            policy.close()
            logger.info.assert_not_called()
            self.assertEqual(gc.isenabled(), enabled)
            policy = TrainingGC(200)
            policy.start(0, 0, logger, self.device)
            policy.close()
            self.assertEqual(gc.isenabled(), enabled)


if __name__ == "__main__":
    unittest.main()
