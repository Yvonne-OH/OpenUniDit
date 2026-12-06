"""Protect the source and reject incomplete or conflicting visual directions."""
import re


WORDS = re.compile(r"[^\W_]+(?:[’'-][^\W_]+)*")
LETTERING = re.compile(
    r"""["“”「」『』]|(?<!\w)'[^'\n]+'(?!\w)|\b(?:typography|lettering|inscription|watermark|slogan|logo|subtitle)\b|"""
    r"\b(?:text|title|label|sign|poster|banner|ticket)\s+(?:reads?|says?|reading|saying|displaying|displays?|bearing|printed|written|spells?|titled|with the words)\b",
    re.I,
)


# These additions can alter lighting, view or layout across the entire image.
# Permit them only when that cue is already present in the user's specification.
SCENE_CUES = (
    r"\bshadows?\b", r"\b(?:fog|foggy|mist|misty|haze|hazy)\b", r"\bneon\b",
    r"\b(?:rim[- ]lit|rim light(?:ing)?|backlit|backlight(?:ing)?)\b",
    r"\bleft\b", r"\bright\b", r"\boverhead\b", r"\b(?:aerial|bird.s.eye)\b",
    r"\bcool\b", r"\bwarm(?:th)?\b",
)


def keep_reason(prompt):
    if LETTERING.search(prompt) or re.search(r'\b[A-Z]{2,}(?: [A-Z]{2,})+\b',prompt):
        return "protected lettering"
    return None


# Respect an explicitly narrow, distant or intentionally obscured view.
SPECIFIC_VIEW = re.compile(
    r"\b(?:close[ -]?up|macro|detail|crop(?:ped)?|portrait|headshot|from the waist|"
    r"partial(?:ly)?|hidden|occlud\w*|obscur\w*|silhouette|distant|panoram\w*|"
    r"zoom\w*|reflection|through|inside|behind|only)\b", re.I)
LOCAL_CUES = re.compile(
    r"\b(?:close[ -]?up|macro|zoom\w*|weave|fibers?|stitch\w*|talons?|seams?|"
    r"string intersections?|highlights?|scratches|fine grain|reflections?|mesh|"
    r"perch\w*|clutch\w*|grip\w*|press(?:es|ed|ing)? (?:on|into|against))\b", re.I)


def simple_photo(prompt):
    match = re.fullmatch(r"(?:a |an )?(?:photo|photograph|picture|image) of (.{1,100}?)\.?",
                         prompt.strip(), re.I)
    if not match or SPECIFIC_VIEW.search(prompt) or keep_reason(prompt):
        return None
    subject = match[1]
    if not re.fullmatch(r"[a-zA-Z0-9 -]+", subject):
        return None
    return subject


def framing_fallback(prompt):
    subject = simple_photo(prompt)
    if subject:
        if re.search(r"\b(?:and|above|below|left of|right of|beside|next to)\b", subject, re.I):
            return "The surroundings extend continuously around the subjects, with consistent perspective and natural scale throughout the scene."
        if re.search(r"\b(?:two|three|four|five|six|seven|eight|nine|ten|several|many|[2-9])\b", subject, re.I):
            return "Every object is individually visible within the frame, with enough space to count the entire group at a glance."
        return "The complete subject fits comfortably inside the frame, its overall shape clearly visible with space around the edges."
    return None


def refine(prompt, candidate, truncated, max_words):
    text = candidate.strip()
    # The editor can return a caption with a photography prefix. Drop that
    # redundant prefix for photographic inputs before validating the addition.
    if re.match(r"^(?:an? )?(?:photo|photograph) of ", prompt.strip(), re.I):
        body = re.sub(r"^(?:an? )?(?:photo|photograph) of\s+", "", text, flags=re.I)
        if body != text:
            text = body[:1].upper() + body[1:]
    if text.rstrip(".").upper() == "KEEP":
        return prompt, "model kept original"
    if truncated:
        return prompt, "addition reached token limit"
    words = WORDS.findall(text)
    if not 6 <= len(words) <= max_words or len(text.splitlines()) != 1:
        return prompt, "addition outside phrase budget"
    if re.search(r"[:\[\]{}]|^[-*#]|^(?:the image|this image|a photograph|a photo of|output\b|add\b|keep\b)",text,re.I):
        return prompt, "not a single visual detail"
    if not re.fullmatch(r"[A-Za-z][A-Za-z\s.,;’'–—\-]*",text) or text.lower().strip(".") in prompt.lower():
        return prompt, "duplicate or invalid detail"
    if simple_photo(prompt) and any(m[0].lower() not in prompt.lower() for m in LOCAL_CUES.finditer(text)):
        return prompt, "unrequested detail view or interaction"
    if any(re.search(cue, text, re.I) and not re.search(cue, prompt, re.I) for cue in SCENE_CUES):
        return prompt, "new lighting or composition instruction"
    # Matching a cue as a substring is insufficient when the user disallows it.
    exclusions = re.findall(r"\b(?:no|without|excluding)\s+(?:any\s+)?([a-z]+)", prompt.lower())
    if any(re.search(r"\b" + re.escape(word.rstrip("s")) + r"s?\b", text, re.I) for word in exclusions):
        return prompt, "overlaps an explicit exclusion"
    extra_counts = r"\b(?:second|third|another|additional|extra|two|three|four|five|six|seven|eight|nine|ten|dozen|pair)\b"
    if any(not re.search(r"\b" + word + r"\b", prompt, re.I) for word in re.findall(extra_counts, text.lower())):
        return prompt, "new count or additional subject"
    terminal = " " if prompt.rstrip().endswith((".", "!", "?")) else ". "
    return prompt + terminal + text.rstrip(".") + ".", None
