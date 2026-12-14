"""Validate the complete caption before handing it to the semantic reviewer."""
import re
import unicodedata

from scene_translation import QUOTED


def lettering(prompt):
    spans = []
    start = 0
    bare = r"\b[A-Z]{2,}(?: [A-Z]{2,})+\b"
    for match in QUOTED.finditer(prompt):
        spans.extend(re.findall(bare, prompt[start:match.start()]))
        spans.append(next(s for s in match.groups() if s is not None))
        start = match.end()
    return [s for s in [*spans, *re.findall(bare, prompt[start:])] if s]


def rejection_reason(original, caption, cut):
    if cut:
        return "generation length limit"
    if not caption:
        return "empty caption"
    if len(caption.splitlines()) != 1 or re.search(r"^\s*[`#{\[]|</?think>|<\|im_|__PE_TEXT_", caption):
        return "invalid caption format"
    if original.strip() == caption:
        return "unchanged caption"
    spans = lettering(original)
    # Check multiplicity even when the same words also occur within a longer literal.
    for span in set(spans):
        if original.count(span) != caption.count(span):
            return "changed display lettering"
    prose = caption
    for span in sorted(set(spans), key=len, reverse=True):
        prose = prose.replace(span, "")
    if not re.search(r"[A-Za-z]", prose) or any(
        ch.isalpha() and "LATIN" not in unicodedata.name(ch, "") for ch in prose
    ):
        return "scene directions must be English"
    return None
