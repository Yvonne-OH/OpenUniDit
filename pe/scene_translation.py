"""Separate Chinese scene directions from verbatim lettering before PE."""
import json
import re
import unicodedata

from prompt_format import chat

HAN = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
QUOTED = re.compile(r"""“([^”]*)”|「([^」]*)」|『([^』]*)』|"([^"\n]*)"|‘([^’]*)’|(?<!\w)'([^'\n]+)'(?!\w)""")
SLOT = re.compile(r"__PE_TEXT_\d+__")
TRANSLATION_SYSTEM = (
    "Translate Chinese visual scene directions into faithful, idiomatic English for a text-to-image model. "
    "Return only the complete English prompt. Retain every subject, count, relationship, font, placement, "
    "hierarchy and style requested. Each __PE_TEXT_N__ token stands for a verbatim quoted passage. "
    "Use every token exactly once, in its original order and with no added quotation marks. "
    "Do not add image content or commentary. All scene directions must be English."
)


# Descriptive quotations such as 采用“赛博朋克”风格 are scene prose.
STYLE_AFTER = re.compile(r"^\s*(?:的)?(?:风格|美学|摄影手法|构图风格)")
BARE_TEXT = re.compile(
    r"(?:写着|写有|印着|印有|刻着|刻有|文字为|字样为|标语为|标题为|显示文字)"
    r"\s*[:：]?\s*([^，,。；;！？!?\n]+)"
)


def unquoted_text_cues(prompt):
    masked = QUOTED.sub("□", prompt)
    return any("□" not in m.group(1) and not re.match(r"^[，,]\s*(?:例如|如|即)\s*□", masked[m.end():])
               for m in BARE_TEXT.finditer(masked))


def extraction_prefix(tokenizer, item, effort):
    return chat(tokenizer, [
        {"role": "system", "content": (
            "Identify the exact unquoted lettering explicitly required to appear in this image. "
            "Return only a JSON list of exact source substrings in source order. Do not include "
            "quoted passages, descriptions, typography instructions, generic sign contents or inferred wording. "
            "Return [] if no exact unquoted text is specified.")},
        {"role": "user", "content": item},
    ], effort)


def mask_unquoted(masked, spans, literals):
    if not isinstance(literals, list) or any(not isinstance(x, str) or not x.strip() for x in literals):
        raise ValueError("expected a list of literal text spans")
    originals = {f"__PE_TEXT_{i}__": s for i, s in enumerate(spans)}
    cursor = 0
    matches = []
    for literal in literals:
        start = masked.find(literal, cursor)
        if start < 0 or "__PE_TEXT_" in literal:
            raise ValueError("unquoted lettering must exactly match the user's source text")
        matches.append((start, start + len(literal), literal))
        cursor = start + len(literal)
    matches.extend((m.start(), m.end(), originals[m.group()]) for m in SLOT.finditer(masked))
    pieces, values, cursor = [], [], 0
    for start, end, literal in sorted(matches):
        pieces.extend([masked[cursor:start], f"__PE_TEXT_{len(values)}__"])
        values.append(literal)
        cursor = end
    return "".join(pieces) + masked[cursor:], values


def mask_scene(prompt):
    """Return a masked Chinese scene and its quoted literals, or None for other inputs."""
    if not HAN.search(prompt):
        return None
    if SLOT.search(prompt):
        raise ValueError("Prompt contains a reserved PE lettering placeholder")
    spans = []

    def replace(match):
        value = next(v for v in match.groups() if v is not None)
        if STYLE_AFTER.match(prompt[match.end():]):
            return value
        spans.append(value)
        return f"__PE_TEXT_{len(spans) - 1}__"

    masked = QUOTED.sub(replace, prompt)
    if not HAN.search(masked):
        return None
    return masked, spans


def translation_prefix(tokenizer, item, effort):
    return chat(tokenizer, [{"role": "system", "content": TRANSLATION_SYSTEM},
                            {"role": "user", "content": json.dumps(item, ensure_ascii=False)}], effort)


def restore_scene(answer, spans):
    answer = " ".join(answer.split())
    if SLOT.findall(answer) != [f"__PE_TEXT_{i}__" for i in range(len(spans))]:
        raise ValueError("missing, repeated or reordered lettering placeholders")
    literals = dict(zip(SLOT.findall(answer), spans))
    prose = SLOT.sub("", answer)
    if (not re.search(r"[A-Za-z]+", prose) or
            any(ch.isalpha() and "LATIN" not in unicodedata.name(ch, "") for ch in prose) or
            re.search(r"(^\s*[`{\[]|</?think>|__PE_)", prose, re.I)):
        raise ValueError("scene directions must be plain English")
    # The source may contain repeated text, punctuation, spaces or digits.
    # Insert the stored Unicode strings only after validating the translation.
    return SLOT.sub(lambda m: '“' + literals[m.group()] + '”', answer)
