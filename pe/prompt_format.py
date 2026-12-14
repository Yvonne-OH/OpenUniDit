import json
from pathlib import Path

from sft_format import SYSTEM, prefix as training_prefix


FORMAT_VERSION = "sft-caption-v1"
CHECK_SYSTEM = Path(__file__).with_name("system_prompt.txt").read_text(encoding="utf-8").strip()


def prefix(tokenizer, prompt, effort):
    if effort != "off":
        raise ValueError("The adapter was trained with reasoning_effort=off")
    return training_prefix(tokenizer, prompt)


def chat(tokenizer, messages, effort):
    return list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               reasoning_effort=effort, return_dict=False))


def check_prefix(tokenizer, item, effort):
    original, caption = item
    payload = {"brief_user_prompt": original, "expanded_caption": caption}
    return chat(tokenizer, [{"role": "system", "content": CHECK_SYSTEM},
                            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}], effort)


def repair_prefix(tokenizer, item, effort):
    return chat(tokenizer, [
        {"role": "system", "content": (
            "Write a complete standalone English image caption for the user's brief prompt. "
            "Start fresh from the original scene. Preserve the original subjects, counts, spatial "
            "relations, viewpoint, exclusions, wording, and medium. Develop the scene across several "
            "sentences, covering overall composition, the visible subjects and their arrangement, "
            "material, light and setting where compatible. The training long captions are usually "
            "150 to 300 English words. Aim for that range when the scene supports it. Keep the whole "
            "scene in view unless a close-up is requested. No invented plot, actions, extra focal "
            "subjects, camera metadata, image-analysis commentary or repeated filler. Use unmarked, unbranded surfaces unless the original requests lettering. Never introduce logos, symbols, lettering, a new prop for a subject to perch on, or actions between the subjects without a request. Keep relative scale plausible and compose ordinary objects in a single continuous scene. Quote all "
            "requested displayed words verbatim in their original language. Return one paragraph only.")},
        {"role": "user", "content": json.dumps(item, ensure_ascii=False)},
    ], effort)
