"""Compare four same-seed CFG 6 runs against their original prompts with PickScore."""
import argparse
import json
from pathlib import Path
from statistics import mean

from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor


def features(output):
    return output if torch.is_tensor(output) else output.pooler_output


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "previous", "revised", "base_draft", "model"):
        parser.add_argument("--" + name.replace("_", "-"), required=True, type=Path)
    args = parser.parse_args()
    runs = [args.baseline, args.previous, args.revised, args.base_draft]
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModel.from_pretrained(args.model, local_files_only=True).eval().cuda()
    rows = []
    for group in ("short", "mid", "long"):
        paths = [run / group / "shift_3_cfg_6" for run in runs]
        manifests = [json.loads((p / "manifest.json").read_text()) for p in paths]
        settings = [{k: v for k, v in m.items() if k != "images"} for m in manifests]
        if any(s != settings[0] for s in settings) or settings[0]["guidance_scale"] != 6:
            raise ValueError("Inconsistent sampling parameters")
        for entries in zip(*(m["images"] for m in manifests), strict=True):
            original = entries[0]
            images = []
            for directory, entry in zip(paths, entries, strict=True):
                if any(entry[k] != original[k] for k in ("file", "index", "seed")):
                    raise ValueError("Mismatched images across runs")
                with Image.open(directory / entry["file"]) as im:
                    images.append(im.convert("RGB"))
            inputs = processor(images=images, return_tensors="pt").to("cuda")
            prompt = original["prompt"]
            tokens = processor.tokenizer(prompt, truncation=False, verbose=False)["input_ids"]
            text = processor(text=[prompt], return_tensors="pt", truncation=True, max_length=77).to("cuda")
            img_f = F.normalize(features(model.get_image_features(**inputs)).float(), dim=-1)
            txt_f = F.normalize(features(model.get_text_features(**text)).float(), dim=-1)
            scores = (model.logit_scale.exp() * txt_f @ img_f.T)[0].tolist()
            rows.append(dict(group=group, index=original["index"], text_tokens=len(tokens), scores=scores))
    summary = {}
    for idx, label in ((0, "baseline"), (1, "previous"), (3, "base_draft")):
        summary[label] = {}
        for group in ("short", "mid", "long", "all"):
            deltas = [r["scores"][2] - r["scores"][idx] for r in rows if group in ("all", r["group"])]
            wins = sum(d > 1e-4 for d in deltas)
            losses = sum(d < -1e-4 for d in deltas)
            summary[label][group] = dict(wins=wins, ties=len(deltas)-wins-losses, losses=losses,
                                         mean_logit_delta=mean(deltas))
    out = dict(model=args.model.name, cfg=6, score_order=["baseline", "previous", "revised", "base_draft"],
               evaluator_truncated=sum(r["text_tokens"] > 77 for r in rows), tie_threshold=1e-4,
               results=summary, rows=rows)
    (args.revised / "pickscore-cfg6.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
