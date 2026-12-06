import json
from pathlib import Path

SYSTEM = Path(__file__).with_name("system_prompt.txt").read_text(encoding="utf-8").strip()
DRAFT_SYSTEM = ("Expand the user's text-to-image prompt in English, preserving every explicit constraint. "
                "Imagine a single continuous photographic scene for ordinary photo requests. Ground all named objects in that scene and preserve the requested scale. Use ordinary passive placement when needed. Avoid inventing an action or zooming in on a part. Return only the prompt.")


USER_INSTRUCTION = (
    "The brief_user_prompt field contains the user's brief text-to-image prompt. "
    "Expand it in English without changing what the user means. Preserve the subjects, their counts, "
    "attributes and relationships, the intended framing, and any exact text to be shown in the image."
)


def expansion_request(original, **context):
    payload = {"brief_user_prompt": original, **context}
    return USER_INSTRUCTION + "\n" + json.dumps(payload, ensure_ascii=False)


def chat(tokenizer, messages, effort):
    return list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               reasoning_effort=effort, return_dict=False))


def prefix(tokenizer, prompt, effort):
    return chat(tokenizer,[{"role":"system","content":DRAFT_SYSTEM},{"role":"user","content":expansion_request(prompt)}], effort)


def editor_prefix(tokenizer, item, effort):
    return chat(tokenizer, [{"role":"system","content":SYSTEM},
                            {"role":"user","content":expansion_request(**item)}], effort)


CHECK_SYSTEM = """Check whether the addition preserves the original scene at its requested scale. A means compatible. B means it shifts attention to a component or texture, crops a requested whole subject, invents an action, substitutes a picture or reflection for an actual object, changes a count, binding, exclusion, framing or spatial relation, or introduces a distracting prop. Accept a physically coherent single scene and ordinary passive placement when the original leaves placement open. Reject presentation instructions that invite a grid or repeated views unless the user asked for them. Return only A or B in your final answer. When the original explicitly requests a detail view or contact, honor it."""

def check_prefix(tokenizer, item, effort):
    original, addition = item
    return chat(tokenizer, [{"role":"system","content":CHECK_SYSTEM},
                            {"role":"user","content":json.dumps({"original":original,"addition":addition},ensure_ascii=False)}], effort)
