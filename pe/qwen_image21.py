"""Prepare grouped Giga captions with the standalone official Qwen-Image-2.1 PE."""
import json
import os
from pathlib import Path
import re
import sys

MODEL_ID = "Qwen/Qwen-Image-2.1-PE-T2I"
FORMAT = "qwen-image-2.1-pe-t2i-v1"
ROOT = Path("/home/jovyan/pfs/users/zhanqian.wu")


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tqdm import tqdm
    from refinement import lettering

    out = Path(sys.argv[1])
    counts = list(map(int, sys.argv[2:]))
    prompts = json.load(sys.stdin)
    if len(counts) != 3 or sum(counts) != len(prompts):
        raise ValueError("Prompt counts do not match the input")
    path = ROOT / "ckpt" / MODEL_ID.split("/")[1]
    system = (path / "system_prompt.txt").read_text().strip()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    image_tok = AutoTokenizer.from_pretrained(ROOT / "ckpt/Qwen3.5-9B", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
    ).eval()
    torch.manual_seed(42)
    rows = []
    for group, count in zip(("short", "mid", "long"), counts):
        for i in range(count):
            rows.append(dict(prompt=prompts[len(rows)], group=group, index=i))
    size = int(os.getenv("QWEN21_PE_BATCH_SIZE", "12"))
    if size < 1:
        raise ValueError("QWEN21_PE_BATCH_SIZE must be positive")
    pending = list(range(len(rows)))
    options = dict(max_new_tokens=16256, do_sample=True, temperature=1.0, top_p=.95, top_k=20)
    with tqdm(total=len(rows), desc="Qwen 官方 PE", unit="条") as progress, torch.inference_mode():
        for attempt in range(3):
            retry = []
            for start in range(0, len(pending), size):
                group = pending[start:start+size]
                requests = []
                for i in group:
                    request = prompts[i]
                    if attempt and rows[i].get("missing_lettering"):
                        requested = json.dumps(rows[i]["missing_lettering"], ensure_ascii=False)
                        request += "\nPreserve the exact displayed lettering, including capitalization and spacing: " + requested
                    requests.append(request)
                texts = [tok.apply_chat_template(
                    [{"role":"system","content":system},{"role":"user","content":request}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=True) for request in requests]
                inputs = tok(texts, padding=True, return_tensors="pt").to(model.device)
                generated = model.generate(**inputs, **options)
                outputs = tok.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
                for i, output in zip(group, outputs, strict=True):
                    answer = output.partition("</think>")[2].strip()
                    try:
                        obj = json.loads(answer)
                        caption, ratio = obj["rewritten_prompt"].strip(), obj["wh_ratio"]
                        if not caption or not re.fullmatch(r"[1-9]\d*:[1-9]\d*", ratio):
                            raise ValueError("Invalid caption or ratio")
                        caption = re.sub(r"[\r\n]+", " ", caption)
                        missing = [span for span in lettering(prompts[i]) if span not in caption]
                        if missing:
                            rows[i]["missing_lettering"] = missing
                            raise ValueError("Missing requested lettering")
                    except (ValueError, KeyError, TypeError, AttributeError) as e:
                        print(f"PE retry index={i}, attempt={attempt+1}: {type(e).__name__}", file=sys.stderr)
                        retry.append(i)
                        continue
                    chat = image_tok.apply_chat_template([{"role":"user","content":caption}],
                               tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    if attempt and rows[i].get("missing_lettering"):
                        rows[i]["lettering_retry"] = rows[i].pop("missing_lettering")
                    rows[i].update(expanded=caption, effective_prompt=caption, wh_ratio=ratio,
                                   image_encoder_tokens=len(image_tok(chat).input_ids), attempt=attempt+1)
                    progress.update()
                (out / "progress.json").write_text(json.dumps(rows, ensure_ascii=False))
            pending = retry
            if not pending:
                break
    if pending:
        raise ValueError(f"Official PE did not return valid captions for {pending}")
    for name in ("short","mid","long"):
        (out / f"{name}.txt").write_text("".join(r["effective_prompt"] + "\n" for r in rows if r["group"] == name))
    (out / "manifest.json").write_text(json.dumps(dict(model=MODEL_ID, model_path=str(path), format_version=FORMAT,
                  draft_mode="official", system_prompt=system, enable_thinking=True, generation=options,
                  pe_seed=42, batch_size=size, prompts=rows), ensure_ascii=False, indent=2))
    (out / "progress.json").unlink()


if __name__ == "__main__":
    main()
