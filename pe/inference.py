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
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

from prompt_format import prefix, editor_prefix, check_prefix
from refinement import framing_fallback, keep_reason, refine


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
def generate(model, tokenizer, prompts, limit, formatter, effort, reasoning_budget):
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
    out = model.generate(input_ids=batch, attention_mask=mask, do_sample=False, use_cache=True,
                         max_new_tokens=token_limit, eos_token_id=eos, pad_token_id=pad, **extra)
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
    group.add_argument("--prompt", action="append", help="English image prompt; repeat for a batch")
    group.add_argument("--stdin", action="store_true", help="Read a JSON array of English prompts")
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
    if limit < 1 or size < 1:
        parser.error("max_new_tokens and batch_size must be positive")
    adapter = resolve_adapter(Path(cfg["training_run"]), args.adapter)
    base = cfg["base_model"]
    policy = {"max_added_words": 48, **cfg.get("refinement", {})}
    if policy["max_added_words"] < 6:
        parser.error("refinement requires max_added_words >= 6")
    effort = cfg.get("reasoning_effort", "high")
    budget = int(cfg.get("reasoning_max_tokens", 512))
    if effort not in ("low", "high", "xhigh", "off") or budget < 1:
        parser.error("Invalid reasoning settings")
    rows = []
    eligible = []
    for prompt in prompts:
        reason = keep_reason(prompt)
        row = dict(prompt=prompt, expanded=prompt, adapter=str(adapter), truncated=False,
                   candidate=None, candidate_truncated=False, keep_reason=reason,
                   reasoning_effort=effort, reasoning_max_tokens=budget,
                   draft_mode="base" if args.base_draft else "adapter")
        rows.append(row)
        if reason is None:
            eligible.append(row)
    if eligible:
        tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=True)
        print(f"Refining {len(eligible)}/{len(rows)} prompts with {adapter}", file=sys.stderr)
        model = load_model(base, adapter)
        for offset in range(0, len(eligible), size):
            chunk = eligible[offset:offset + size]
            inputs = [row["prompt"] for row in chunk]
            with model.disable_adapter() if args.base_draft else nullcontext():
                drafts = list(generate(model, tok, inputs, limit, prefix, effort, budget))
            # The fine-tuned adapter proposes detail. The same model's instruction
            # weights edit it without the long-caption behavior learned during SFT.
            for row, (draft, cut, thought_count) in zip(chunk, drafts, strict=True):
                row.update(draft=draft, draft_truncated=cut, draft_reasoning_tokens=thought_count)
            pending = chunk
            for attempt in range(2):
                requests = []
                for row in pending:
                    request = {"original": row["prompt"], "draft": row["draft"]}
                    if attempt:
                        request.update(rejected=row["candidate"], reason=row["keep_reason"],
                                       revision="Describe the requested subjects at their original scale, in one continuous physical setting. "
                                                "Avoid lighting, colors, directions, shadows, new objects or counts.")
                        row["first_attempt"] = {key: row.get(key) for key in
                                                ("candidate", "keep_reason", "semantic_check")}
                        row.pop("semantic_check", None)
                    requests.append(request)
                with model.disable_adapter():
                    edits = list(generate(model, tok, requests,
                                          104, editor_prefix, effort, budget))
                for row, (reply, edit_cut, thought_count) in zip(pending, edits, strict=True):
                    try:
                        decoded = json.loads(reply)
                        candidate = decoded.get("detail", "") if isinstance(decoded, dict) else ""
                        if not isinstance(candidate, str):
                            candidate = ""
                    except ValueError:
                        candidate = ""
                    incomplete = edit_cut
                    expanded, reason = refine(row["prompt"], candidate, incomplete, policy["max_added_words"])
                    row.update(expanded=expanded, editor_reply=reply, editor_reasoning_tokens=thought_count,
                               candidate=candidate, candidate_truncated=incomplete, keep_reason=reason)
                review = [row for row in pending if row["keep_reason"] is None]
                if review:
                    with model.disable_adapter():
                        checks = generate(model, tok, [(r["prompt"], r["candidate"]) for r in review],
                                          32, check_prefix, effort, budget)
                        for row, (choice, cut, thought_count) in zip(review, checks, strict=True):
                            row["review_reasoning_tokens"] = thought_count
                            choice = choice.strip().rstrip(".") if not cut else ""
                            row["semantic_check"] = choice
                            if choice != "A":
                                row.update(expanded=row["prompt"], keep_reason="semantic review rejected addition")
                pending = [row for row in pending if row["keep_reason"] is not None]
                if not pending:
                    break
            for row in chunk:
                if row["keep_reason"]:
                    fallback = framing_fallback(row["prompt"])
                    if fallback:
                        expanded, reason = refine(row["prompt"], fallback, False, policy["max_added_words"])
                        if reason is None:
                            row.update(expanded=expanded, rejected_reason=row["keep_reason"],
                                       keep_reason=None, expansion_source="framing_fallback")
                elif row["candidate"]:
                    row["expansion_source"] = "model"
    dest = os.fdopen(os.dup(3), "w", encoding="utf-8") if os.environ.get("PE_RESULT_FD") == "3" else sys.stdout
    for row in rows:
        print(json.dumps(row, ensure_ascii=False), file=dest, flush=True)


if __name__ == "__main__":
    main()
