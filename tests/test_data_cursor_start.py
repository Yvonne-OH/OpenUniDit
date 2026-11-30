"""A new data phase gets a full budget without losing inherited weight steps."""
import json
import logging
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch
from test_stage1_training_runtime import helper_namespace
from optimizations.data_cursor_start import (
    configure_data_cursor_start, dataset_max_steps, parse_data_cursor_start, stamp_data_origin)


class DataCursorStartTest(unittest.TestCase):
    def test_default_auto_and_invalid_values(self):
        self.assertEqual(parse_data_cursor_start(), "auto")
        self.assertEqual(parse_data_cursor_start(0), 0)
        for value in (False, True, 1, -1, None, 0.0, "0", "restart"):
            with self.assertRaises(ValueError):
                parse_data_cursor_start(value)
        e = SimpleNamespace(giga_data_cursor={"epoch": 1, "batch_offset": 7})
        self.assertEqual(configure_data_cursor_start(e, {}, 90), 0)
        self.assertEqual(e.giga_data_cursor, {"epoch": 1, "batch_offset": 7})
        self.assertEqual(dataset_max_steps(100, 2, 2), 100)

    def test_zero_clears_external_cursor_and_gives_two_additional_epochs(self):
        e = SimpleNamespace(giga_data_cursor={"epoch": 1, "batch_offset": 800,
                                               "data_origin_step": 40000},
                            giga_ready_resume_state={"epoch": 1}, giga_resume_from_output=False)
        origin = configure_data_cursor_start(e, {"data_cursor_start": 0}, 92000)
        self.assertEqual(origin, 92000)
        self.assertIsNone(e.giga_data_cursor)
        self.assertIsNone(e.giga_ready_resume_state)
        ns = helper_namespace()
        class Sampler:
            def __len__(self): return 100
        self.assertEqual(ns['restore_data_cursor'](e, Sampler(), 92000-origin, 2,
                                                   logging.getLogger('test')), (0, 0))
        end = dataset_max_steps(100, 2, 2, origin)
        self.assertEqual(end, 92100)
        self.assertEqual((end-92000)*2, 2*100)

    def test_checkpoint_roundtrip_resumes_cursor_without_extending_budget(self):
        ns = helper_namespace()
        e = SimpleNamespace(module=SimpleNamespace(), load_full_weights=lambda state: (1,0,0))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            external = root/'step-00092000.pt'
            torch.save({'w': torch.tensor(2.)}, external)
            external.with_suffix('.json').write_text(json.dumps({'step': 92000,
                'samples_seen': 139822704, 'data_cursor': {'epoch': 1, 'batch_offset': 14}}))
            out = root/'new'
            step = ns['load_pure_weights'](e, out, fallback_path=external)
            self.assertFalse(e.giga_resume_from_output)
            origin = configure_data_cursor_start(e, {'data_cursor_start': 0}, step)
            e.giga_data_cursor = {'version': 2, 'rank_cursors': [
                {'epoch': 0, 'batch_offset': 20, 'consumed_ranges': [[22,24]]}]}
            stamp_data_origin(e)
            own = out/'checkpoints/weights/step-00092010.pt'
            own.parent.mkdir(parents=True)
            torch.save({'w': torch.tensor(3.)}, own)
            own.with_suffix('.json').write_text(json.dumps({'step': 92010,
                'samples_seen': 139822704+1280, 'data_cursor': e.giga_data_cursor}))
            for mode in (0, 'auto'):
                resumed = SimpleNamespace(module=SimpleNamespace(), load_full_weights=lambda state: (1,0,0))
                step = ns['load_pure_weights'](resumed, out, fallback_path=external)
                self.assertTrue(resumed.giga_resume_from_output)
                saved = resumed.giga_data_cursor
                self.assertEqual(configure_data_cursor_start(resumed, {'data_cursor_start':mode}, step), origin)
                self.assertEqual(resumed.giga_data_cursor, saved)
                self.assertEqual(dataset_max_steps(100,2,2,origin)-step, 90)
                self.assertEqual(resumed.giga_samples_seen,139822704+1280)

    def test_existing_unmarked_output_cannot_silently_reset(self):
        e = SimpleNamespace(giga_resume_from_output=True,giga_data_cursor={'epoch':1})
        with self.assertRaisesRegex(ValueError, 'existing output'):
            configure_data_cursor_start(e, {'data_cursor_start':0}, 92000)

    def test_corrupt_origin_and_missing_cursor_rejected(self):
        for origin in (True,-1,92001,'92000'):
            e=SimpleNamespace(giga_resume_from_output=True,giga_data_cursor={'data_origin_step':origin})
            with self.assertRaises(ValueError):configure_data_cursor_start(e,{},92000)
        with self.assertRaises(ValueError):
            stamp_data_origin(SimpleNamespace(giga_data_origin_step=92000,giga_data_cursor=None))

    def test_rounding_accumulation_budget(self):
        self.assertEqual(dataset_max_steps(101,2,3,92000),92068)


if __name__ == '__main__':
    unittest.main()
