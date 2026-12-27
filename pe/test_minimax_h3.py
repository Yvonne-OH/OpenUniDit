import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from minimax_h3 import messages_for, parse_output, restore_rows, write_json


class H3CaptionTests(unittest.TestCase):
    def test_lettering_and_language(self):
        source = 'A sign reading “春日书市” next to a book titled STORIES OF THE SEA.'
        caption = 'A blue sign reading “春日书市” stands beside the book STORIES OF THE SEA.'
        ratios = ["4:3"]
        def output(text):
            data = json.dumps(dict(expanded_caption=text, aspect_ratio="4:3"), ensure_ascii=False)
            return "</think>\n```json\n" + data + "\n```"
        self.assertEqual(parse_output(output(caption), ratios, source), (caption, "4:3"))
        for invalid in (caption.replace("STORIES", "Stories"), "市场 " + caption):
            with self.assertRaises(ValueError):
                parse_output(output(invalid), ratios, source)
        self.assertIn("STORIES OF THE SEA", messages_for({"prompt": source}, "{}", "", False)[0]["content"])

    def test_restore_valid_rows_only(self):
        header = {"model": "h3", "progress_version": 2}
        inputs = [dict(group="short", index=i, prompt=p) for i, p in enumerate(["a cat", "a dog"])]
        completed = dict(expanded="A white cat.", effective_prompt="A white cat.", wh_ratio="1:1", output_mode="json")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "progress.json"
            write_json(path, dict(**header, prompts=[dict(**inputs[0], **completed), inputs[1]]))
            rows = [dict(r) for r in inputs]
            restore_rows(path, header, rows, ["1:1"])
            self.assertEqual(rows[0]["effective_prompt"], "A white cat.")
            self.assertNotIn("expanded", rows[1])
            with self.assertRaises(ValueError):
                restore_rows(path, header, list(reversed(inputs)), ["1:1"])
            with self.assertRaises(ValueError):
                restore_rows(path, dict(header, progress_version=3), inputs, ["1:1"])


if __name__ == "__main__":
    unittest.main()
