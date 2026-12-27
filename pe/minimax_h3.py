"""MiniMax-H3-Image-PE T2I inference for Giga on a single H800."""
from contextlib import ExitStack
import json
import os
import re
from pathlib import Path
import sys

MODEL_ID = "MiniMaxAI/MiniMax-H3-Image-PE"
FORMAT = "minimax-h3-image-pe-t2i-h800-v1"
MODEL_DIR = Path("/home/jovyan/pfs/users/zhanqian.wu/ckpt/MiniMax-H3-Image-PE")


def load_h800_model(path):
    """Expand the released ModelOpt E2M1 weights to BF16 in GPU memory."""
    import torch
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, Qwen3_5ForCausalLM
    from tqdm import tqdm

    config = AutoConfig.from_pretrained(path, local_files_only=True).text_config
    with init_empty_weights():
        model = Qwen3_5ForCausalLM(config)
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    values = [0., .5, 1., 1.5, 2., 3., 4., 6.]
    lut = torch.tensor(values + [-v for v in values], device="cuda")
    with ExitStack() as stack:
        shards = {name: stack.enter_context(safe_open(path / name, framework="pt", device="cpu"))
                  for name in set(index.values())}

        def tensor(key):
            return shards[index[key]].get_tensor(key).cuda()

        for name, param in tqdm(list(model.named_parameters()), desc="H3 PE 权重", unit="个"):
            key = name.replace("model.", "model.language_model.", 1) if name.startswith("model.") else name
            raw = tensor(key)
            if raw.dtype == torch.uint8:
                scales = tensor(key + "_scale")
                factor = tensor(key + "_scale_2")
                if raw.shape != (param.shape[0], param.shape[1] // 2) or scales.shape != (param.shape[0], param.shape[1] // 16):
                    raise ValueError(f"Unexpected packed tensor shape for {key}")
                weight = torch.empty(param.shape, device="cuda", dtype=torch.bfloat16)
                for start in range(0, raw.shape[0], 512):
                    rows = slice(start, start + 512)
                    packed = raw[rows]
                    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(len(packed), -1, 16)
                    weight[rows] = (lut[codes.long()] * (scales[rows].float() * factor).unsqueeze(-1)).flatten(1)
            else:
                if raw.shape != param.shape or not raw.is_floating_point():
                    raise ValueError(f"Unexpected tensor for {key}")
                weight = raw
            module, attr = name.rsplit(".", 1)
            setattr(model.get_submodule(module), attr, torch.nn.Parameter(weight, requires_grad=False))
    return model.to("cuda").eval()


def validate_caption(caption, original):
    from refinement import lettering
    import unicodedata

    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("Empty H3 caption")
    caption = " ".join(caption.strip().splitlines())
    if re.search(r"</?think>|<\|im_|```", caption) or caption.startswith(("{", "[")):
        raise ValueError("Unexpected model markup in caption")
    prose = caption
    for literal in sorted(set(lettering(original)), key=len, reverse=True):
        if literal not in caption:
            raise ValueError("Missing requested lettering")
        prose = prose.replace(literal, "")
    if not any(ch.isascii() and ch.isalpha() for ch in prose) or any(
        ch.isalpha() and "LATIN" not in unicodedata.name(ch, "") for ch in prose
    ):
        raise ValueError("Expected English scene directions")
    return caption


def parse_output(output, ratios, original, caption_only=False):
    _, end, answer = output.partition("</think>")
    if not end:
        raise ValueError("Missing end of reasoning")
    answer = answer.strip()
    if caption_only:
        return validate_caption(answer, original), None
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", answer, re.S | re.I)
    obj = json.loads(fence[1] if fence else answer)
    if not isinstance(obj, dict) or set(obj) != {"expanded_caption", "aspect_ratio"}:
        raise ValueError("Invalid H3 response schema")
    if obj["aspect_ratio"] not in ratios:
        raise ValueError("Invalid aspect ratio")
    return validate_caption(obj["expanded_caption"], original), obj["aspect_ratio"]


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def restore_rows(path, header, rows, ratios):
    saved = json.loads(path.read_text())
    if any(saved.get(key) != value for key, value in header.items()):
        raise ValueError(f"H3 progress settings differ: {path}")
    for row, previous in zip(rows, saved["prompts"], strict=True):
        if any(previous.get(k) != row[k] for k in ("prompt", "group", "index")):
            raise ValueError(f"H3 progress inputs differ: {path}")
        if "effective_prompt" in previous:
            caption = validate_caption(previous["effective_prompt"], row["prompt"])
            if (caption != previous.get("expanded") or
                    previous.get("wh_ratio") not in ratios and previous.get("output_mode") != "caption_only"):
                raise ValueError(f"Invalid saved H3 caption: {path}")
            row.update(previous)


def messages_for(row, task, system, caption_only):
    from refinement import lettering

    literals = list(dict.fromkeys(lettering(row["prompt"])))
    rules = ("Write the scene description entirely in English. Describe signs by their visual appearance. "
             "Do not invent or transcribe any additional lettering.")
    if literals:
        rules += " Reproduce each required inscription verbatim, including exact uppercase and spaces: " + json.dumps(literals, ensure_ascii=False)
    if caption_only:
        return [{"role": "system", "content": "Expand the user’s brief into a detailed image caption. Preserve every specified subject, relation and visual constraint. " + rules + " After thinking, return just the English caption as one paragraph."},
                {"role": "user", "content": row["prompt"]}]
    if row.get("last_error"):
        rules += " The previous answer failed validation: " + row["last_error"] + ". Return one complete JSON object."
    return [{"role": "system", "content": system + "\n" + rules},
            {"role": "user", "content": task.format(row["prompt"])}]


def main():
    import torch
    from transformers import AutoTokenizer
    from tqdm import tqdm

    out = Path(sys.argv[1])
    counts = list(map(int, sys.argv[2:]))
    prompts = json.load(sys.stdin)
    if len(counts) != 3 or min(counts) < 0 or sum(counts) != len(prompts):
        raise ValueError("Invalid prompt groups")
    template_dir = MODEL_DIR / "prompt/t2i"
    system = (template_dir / "system_prompt.txt").read_text().strip()
    task = (template_dir / "task_prompt.txt").read_text()
    params = json.loads((template_dir / "request_params.json").read_text())
    ratios = params["response_format"]["json_schema"]["schema"]["properties"]["aspect_ratio"]["enum"]
    rows = []
    for group, count in zip(("short", "mid", "long"), counts, strict=True):
        for i in range(count):
            rows.append(dict(group=group, index=i, prompt=prompts[len(rows)]))
    header = dict(format_version=FORMAT, progress_version=2, model=MODEL_ID, seed=42,
                  system_prompt=system, task_prompt=task, request_params=params)
    progress_file = out / "progress.json"
    if source := os.getenv("PE_REUSE_DIR"):
        restore_rows(Path(source) / "progress.json", header, rows, ratios)
    write_json(progress_file, dict(**header, prompts=rows))
    pending = [row for row in rows if "effective_prompt" not in row]
    batch_size = int(os.getenv("H3_PE_BATCH_SIZE", "4"))
    if batch_size < 1:
        raise ValueError("H3_PE_BATCH_SIZE must be positive")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, padding_side="left")
    model = load_h800_model(MODEL_DIR)
    torch.manual_seed(42)
    generation = {k: params[k] for k in ("temperature", "top_p", "top_k", "repetition_penalty")}
    generation.update(do_sample=True, max_new_tokens=params["max_tokens"], pad_token_id=tok.pad_token_id)
    with tqdm(total=len(rows), initial=len(rows)-len(pending), desc="📝 H3 PE 扩写", unit="条") as progress, torch.inference_mode():
        for attempt in range(1, 5):
            caption_only = attempt == 4
            retry = []
            for start in range(0, len(pending), batch_size):
                batch = pending[start:start + batch_size]
                texts = []
                for row in batch:
                    messages = messages_for(row, task, system, caption_only)
                    texts.append(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                 reasoning_effort=params["reasoning_effort"] if attempt == 1 else "low", **params["chat_template_kwargs"]))
                inputs = tok(texts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
                seqs = model.generate(**inputs, **generation)[:, inputs.input_ids.shape[1]:]
                for row, answer in zip(batch, tok.batch_decode(seqs, skip_special_tokens=True), strict=True):
                    try:
                        caption, ratio = parse_output(answer, ratios, row["prompt"], caption_only)
                    except (ValueError, TypeError) as exc:
                        print(f"H3 PE {row['group']}[{row['index']}] attempt {attempt}: {exc}", file=sys.stderr)
                        row["last_error"] = str(exc)
                        retry.append(row)
                        continue
                    row.update(expanded=caption, effective_prompt=caption, wh_ratio=ratio, attempt=attempt)
                    row["output_mode"] = "caption_only" if caption_only else "json"
                    row.pop("last_error", None)
                    progress.update()
                write_json(progress_file, dict(**header, prompts=rows))
            pending = retry
            if not pending:
                break
    if pending:
        raise ValueError(f"H3 PE failed to produce valid captions for {len(pending)} prompts")
    for group in ("short", "mid", "long"):
        (out / f"{group}.txt").write_text("".join(r["effective_prompt"] + "\n" for r in rows if r["group"] == group))
    manifest = dict(format_version=FORMAT, model=MODEL_ID, model_path=str(MODEL_DIR), draft_mode="official",
                    compute_dtype="bfloat16", seed=42, system_prompt=system, task_prompt=task,
                    request_params=params, prompts=rows)
    manifest.update(progress_version=2, batch_size=batch_size)
    write_json(out / "manifest.json", manifest)
    progress_file.unlink()


if __name__ == "__main__":
    main()
