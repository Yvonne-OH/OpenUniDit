"""Qwen4 prompt expansion with the latest committed LoRA adapter."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import sys

import torch
import yaml
from accelerate import dispatch_model
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

from prompt_format import FORMAT_VERSION, prefix, check_prefix, repair_prefix
from scene_translation import (extraction_prefix, mask_scene, mask_unquoted, restore_scene,
                               translation_prefix, unquoted_text_cues)
from refinement import rejection_reason


class FrozenHostEmbedding(torch.nn.Module):
    """Look up the frozen PLE rows in host memory, as in PE training and evaluation."""
    def __init__(self, embedding):
        super().__init__()
        self.weight = embedding.weight.detach()
        self.padding_idx = embedding.padding_idx

    def forward(self, ids):
        return torch.nn.functional.embedding(ids.cpu(), self.weight, self.padding_idx)


def resolve_adapter(run, override):
    if override is None:
        tag = (run / "state" / "latest").read_text().strip()
        if not re.fullmatch(r"step-\d+", tag):
            raise ValueError(f"Invalid committed checkpoint tag: {tag!r}")
        override = run / "adapters" / tag
    path = override.resolve()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if not (path / name).is_file():
            raise FileNotFoundError(path / name)
    return path


def load_model(base, adapter):
    n = torch.cuda.device_count()
    if not n:
        raise RuntimeError("PE inference requires a visible CUDA device")
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        base, dtype=torch.bfloat16, device_map={"": "cpu"}, local_files_only=True, use_kernels=False
    ).eval().requires_grad_(False)
    language = model.model.language_model
    for i in language.config.ple_layer_ids:
        embedding = language.layers[i - 1].ple.ple_embedding
        embedding.ngram_embedding = FrozenHostEmbedding(embedding.ngram_embedding)
    stem = "model.language_model"
    places = {"model.visual": 0, stem + ".embed_tokens": 0, stem + ".rotary_emb": 0,
              stem + ".hyper_connection_mixer": n - 1, "lm_head": n - 1}
    for i in range(len(language.layers)):
        places[f"{stem}.layers.{i}"] = i * n // len(language.layers)
    model = dispatch_model(model, device_map=places, skip_keys="past_key_values")
    return PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True).eval()


@torch.inference_mode()
def generate(model, tokenizer, prompts, limit, formatter, effort, reasoning_budget, stage):
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    pad = eos if tokenizer.pad_token_id is None else tokenizer.pad_token_id
    thinking = effort != "off"
    open_token = tokenizer.convert_tokens_to_ids("<think>")
    close_token = tokenizer.convert_tokens_to_ids("</think>")
    ids = [formatter(tokenizer, p, effort) for p in prompts]
    if any(row[-1] != (open_token if thinking else close_token) for row in ids):
        raise RuntimeError("Tokenizer did not apply requested thinking mode")
    width = max(map(len, ids))
    batch = torch.full((len(ids), width), pad, dtype=torch.long, device="cuda:0")
    mask = torch.zeros_like(batch)
    for i, row in enumerate(ids):
        batch[i, -len(row):] = torch.tensor(row, device=batch.device)
        mask[i, -len(row):] = 1
    extra = {}
    if thinking:
        # Reserve room for the final answer when a reasoning block hits its budget.
        def finish_thinking(input_ids, scores):
            if input_ids.shape[1] == width + reasoning_budget:
                unfinished = ~(input_ids[:, width:] == close_token).any(dim=1)
                scores[unfinished] = -torch.inf
                scores[unfinished, close_token] = 0
            return scores
        extra["logits_processor"] = [finish_thinking]
    token_limit = limit + (reasoning_budget + 1 if thinking else 0)
    terminal = sys.stderr.isatty()
    with tqdm(total=token_limit, desc=f"{stage} · {len(prompts)} 条",
              bar_format="{desc} |{bar}| {n_fmt}/{total_fmt} 解码步上限 [{elapsed}, {rate_fmt}]",
              unit="步", file=sys.stderr, dynamic_ncols=True, mininterval=0.5 if terminal else 10,
              position=1 if terminal else 0, leave=not terminal, colour="cyan") as tokens:
        def show_progress(input_ids, scores):
            # Tensor shapes are host metadata. Reading token values would synchronize the GPU.
            tokens.update(input_ids.shape[1] - width - tokens.n)
            return scores

        extra.setdefault("logits_processor", []).append(show_progress)
        out = model.generate(input_ids=batch, attention_mask=mask, do_sample=False, use_cache=True,
                             max_new_tokens=token_limit, eos_token_id=eos, pad_token_id=pad, **extra)
        tokens.update(out.shape[1] - width - tokens.n)
    for seq in out[:, width:].tolist():
        ended = eos in seq
        if ended:
            seq = seq[:seq.index(eos)]
        thought_count = 0
        if thinking:
            if close_token not in seq:
                yield "", True, len(seq)
                continue
            thought_count = seq.index(close_token)
            seq = seq[thought_count + 1:]
        if open_token in seq or close_token in seq:
            yield "", True, thought_count
            continue
        cut = not ended or len(seq) > limit
        answer = tokenizer.decode(seq[:limit], skip_special_tokens=True).strip()
        yield answer, cut, thought_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt", action="append", help="Image prompt; repeat for a batch")
    group.add_argument("--stdin", action="store_true", help="Read a JSON array of image prompts")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--adapter", type=Path, help="Pin a specific LoRA directory")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--base-draft", action="store_true", help="Ablation: generate the draft with the adapter disabled")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    prompts = json.load(sys.stdin) if args.stdin else args.prompt
    if not isinstance(prompts, list) or not prompts or any(not isinstance(p,str) or not p.strip() for p in prompts):
        parser.error("Expected a nonempty array of nonempty prompts")
    limit = cfg["max_new_tokens"] if args.max_new_tokens is None else args.max_new_tokens
    size = cfg["batch_size"]
    min_words = cfg.get("long_caption_min_words", 150)
    if limit < 1 or size < 1:
        parser.error("max_new_tokens and batch_size must be positive")
    adapter = resolve_adapter(Path(cfg["training_run"]), args.adapter)
    base = cfg["base_model"]
    effort = cfg.get("reasoning_effort", "high")
    budget = int(cfg.get("reasoning_max_tokens", 512))
    if effort not in ("low", "high", "xhigh", "off") or budget < 1:
        parser.error("Invalid reasoning settings")
    rows = []
    translations = []
    for prompt in prompts:
        row = dict(prompt=prompt, expanded=prompt, adapter=str(adapter), truncated=False,
                   candidate=None, candidate_truncated=False, keep_reason=None, format_version=FORMAT_VERSION,
                   draft_reasoning_effort="off",
                   reasoning_effort=effort, reasoning_max_tokens=budget,
                   draft_mode="base" if args.base_draft else "adapter")
        rows.append(row)
        scene = mask_scene(prompt)
        if scene is not None:
            translations.append((row, scene))
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=True)
    print(f"Expanding {len(rows)} prompts with {adapter} · {FORMAT_VERSION}", file=sys.stderr)
    model = load_model(base, adapter)
    ambiguous = [i for i, (row, _) in enumerate(translations) if unquoted_text_cues(row["prompt"])]
    for offset in range(0, len(ambiguous), size):
        indices = ambiguous[offset:offset + size]
        inputs = [translations[i][0]["prompt"] for i in indices]
        with model.disable_adapter():
            replies = list(generate(model, tok, inputs, max(256, max(len(tok.encode(p)) for p in inputs)),
                                    extraction_prefix, effort, budget, "PE 识别无引号字样"))
        for i, (reply, cut, _) in zip(indices, replies, strict=True):
            if cut:
                raise ValueError("Lettering extraction reached the generation limit")
            row, (masked, spans) = translations[i]
            translations[i] = (row, mask_unquoted(masked, spans, json.loads(reply)))
    # Translate once before drafting. This also gives callers a literal-preserving
    # English baseline for paired evaluation. Failed translations never enter sampling.
    for offset in range(0, len(translations), size):
        pending_translations = translations[offset:offset + size]
        for attempt in range(2):
            requests = [{"scene": scene[0]} for _, scene in pending_translations]
            if attempt:
                for request, (row, _) in zip(requests, pending_translations, strict=True):
                    request["correction"] = row["translation_error"]
            translation_limit = max(512, max(len(tok.encode(r["scene"])) for r in requests) * 2)
            with model.disable_adapter():
                answers = list(generate(model, tok, requests, translation_limit, translation_prefix,
                                        effort, budget, "PE 英译 · 保留画面文字"))
            retry = []
            for (row, scene), (answer, cut, tokens) in zip(pending_translations, answers, strict=True):
                try:
                    if cut:
                        raise ValueError("translation reached its output limit")
                    translated = restore_scene(answer, scene[1])
                except ValueError as error:
                    row["translation_error"] = str(error)
                    retry.append((row, scene))
                    continue
                row.pop("translation_error", None)
                row.update(normalized_prompt=translated, expanded=translated, keep_reason=None,
                           display_literals=scene[1], translation_reasoning_tokens=tokens)
            pending_translations = retry
            if not retry:
                break
        if pending_translations:
            raise ValueError("PE could not preserve the lettering while translating the scene: "
                             + pending_translations[0][0]["translation_error"])
    with tqdm(total=len(rows), desc="PE 扩写", unit="条", file=sys.stderr,
              dynamic_ncols=True, position=0, colour="green") as overall:
        for offset in range(0, len(rows), size):
            chunk = rows[offset:offset + size]
            inputs = [row.get("normalized_prompt", row["prompt"]) for row in chunk]
            with model.disable_adapter() if args.base_draft else nullcontext():
                drafts = list(generate(model, tok, inputs, limit, prefix, "off", budget, "PE 完整 caption"))
            pending = []
            for row, original, draft in zip(chunk, inputs, drafts, strict=True):
                caption, cut, tokens = draft
                row.update(draft=caption, draft_truncated=cut, draft_reasoning_tokens=tokens,
                           expansion_source="original")
                pending.append((row, original, caption, cut))
            for attempt in range(2):
                review = []
                for row, original, caption, cut in pending:
                    reason = rejection_reason(original, caption, cut)
                    if not attempt and reason is None and len(caption.split()) < min_words:
                        reason = "draft shorter than training range"
                    row.update(candidate=caption, candidate_truncated=cut, keep_reason=reason)
                    if reason is None:
                        review.append((row, original, caption))
                if review:
                    pairs = [(original, caption) for _, original, caption in review]
                    with model.disable_adapter():
                        checks = list(generate(model, tok, pairs, 32, check_prefix, effort, budget, "PE 完整语义复核"))
                    for (row, _, caption), (choice, cut, tokens) in zip(review, checks, strict=True):
                        choice = choice.strip().rstrip(".") if not cut else ""
                        row.update(semantic_check=choice, review_reasoning_tokens=tokens)
                        if choice == "A":
                            row.update(expanded=caption, expansion_source="base_repair" if attempt else row["draft_mode"])
                        else:
                            row["keep_reason"] = "semantic review rejected caption"
                rejected = [(row, original) for row, original, _, _ in pending if row["keep_reason"]]
                if attempt or not rejected:
                    break
                requests = []
                for row, original in rejected:
                    row["draft_rejection"] = row["keep_reason"]
                    requests.append({"brief_user_prompt": original,
                                     "correction": row["keep_reason"]})
                with model.disable_adapter():
                    repairs = list(generate(model, tok, requests, limit, repair_prefix, effort, budget, "PE 完整 caption 修订"))
                pending = [(row, original, caption, cut) for (row, original), (caption, cut, _) in
                           zip(rejected, repairs, strict=True)]
            overall.update(len(chunk))
    dest = os.fdopen(os.dup(3), "w", encoding="utf-8") if os.environ.get("PE_RESULT_FD") == "3" else sys.stdout
    for row in rows:
        print(json.dumps(row, ensure_ascii=False), file=dest, flush=True)


if __name__ == "__main__":
    main()
