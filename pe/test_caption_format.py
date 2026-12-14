import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from prompt_format import FORMAT_VERSION, SYSTEM, prefix
from refinement import rejection_reason


class Recorder:
    def apply_chat_template(self, messages, **options):
        self.messages, self.options = messages, options
        return [1, 2, 3]


class CaptionFormatTests(unittest.TestCase):
    def test_sft_input_is_bare_user_text(self):
        prompt = 'A poster reading “LIVE  2026”.'
        tok = Recorder()
        self.assertEqual(prefix(tok, prompt, "off"), [1, 2, 3])
        self.assertEqual(tok.messages, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
        self.assertEqual(tok.options["reasoning_effort"], "off")
        with self.assertRaises(ValueError):
            prefix(tok, prompt, "high")

    def test_full_caption_preserves_repeated_letters_and_spacing(self):
        prompt = 'Two blue signs read “春日  书市” and “春日  书市”.'
        caption = 'A blue sign reads “春日  书市” above the door. Another reads “春日  书市” below it.'
        self.assertIsNone(rejection_reason(prompt, caption, False))
        for bad in (caption.replace("  ", " "), caption.split(".")[0], caption + " 一扇门。"):
            with self.subTest(bad=bad):
                self.assertIsNotNone(rejection_reason(prompt, bad, False))
        self.assertIsNotNone(rejection_reason(prompt, caption, True))

    def test_incompatible_cache_then_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "source"
            p.mkdir()
            row = dict(prompt="a chair", group="short", index=0, effective_prompt="A wooden chair.")
            manifest = dict(draft_mode="adapter", adapter="/adapters/step-001031", prompts=[row])
            for group, text in (("short", "A wooden chair.\n"), ("mid", ""), ("long", "")):
                (p / (group + ".txt")).write_text(text)
            script = Path(__file__).with_name("prepare_infer_prompts.py")
            env = {**os.environ, "PE_REUSE_DIR": str(p), "PE_DRAFT_MODE": "adapter", "PE_ADAPTER": manifest["adapter"]}
            for tag in ("legacy", FORMAT_VERSION):
                manifest["format_version"] = tag
                (p / "manifest.json").write_text(json.dumps(manifest))
                dest = root / tag
                result = subprocess.run([sys.executable, str(script), str(dest), "1", "0", "0"],
                                        input=b"a chair\0", capture_output=True, env=env)
                if tag == "legacy":
                    self.assertIn(b"Unset PE_REUSE_DIR", result.stderr)
                    self.assertNotEqual(result.returncode, 0)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual((dest / "short.txt").read_bytes(), (p / "short.txt").read_bytes())
