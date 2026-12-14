"""Opt-in benchmark profiles for model_exp/pe/inference.py."""
import argparse
import json
from functools import wraps
import os
import re
from pathlib import Path
import sys

COMMON = (
    "Treat the input as the user's brief for a single image. Preserve the requested "
    "medium, viewpoint, framing, exclusions and visible actions. Keep named details "
    "early in the caption. Develop the scene in natural English using compatible "
    "visible detail. Keep any requested lettering verbatim in its original language. "
    "If the scene is already specified, favor fidelity over adding words."
)
ONEIG = (
    "Keep the identity, number, action and role of every subject. Bind each color, "
    "accessory and directional relation to its original owner. Preserve cultural "
    "references, the requested medium and composition. Expand an idiom according "
    "to its meaning in the depicted scene. A bicycle kick is a soccer move."
)
PROFILES = {
    "composition": "Apply the composition and fidelity rules to the user's scene.",
    "geneval": (
        "Make every requested instance recognizable. Keep counts exact for counted "
        "categories, attach each color to its own object, and retain the direction "
        "and subject of every spatial relation. Keep two named objects within the "
        "same continuous scene unless the brief asks for panels. Avoid extra copies "
        "in reflections, printed illustrations or background props."
    ),
    "dpg": (
        "Recover the entities and their individual properties from the source. Then "
        "check each action and relation with its actor, object, location and direction. "
        "Retain dependent details such as the material of a particular container on "
        "a specified shelf. Do not transfer a property to a neighboring entity. "
        "Respect explicit alternatives and ambiguity."
    ),
    "oneig-en": ONEIG + " Preserve the full English brief, including details near its end.",
    "oneig-zh": ONEIG + (
        " Use the English scene translation. Preserve Chinese names or cultural "
        "concepts accurately in English and retain requested visible lettering in "
        "its source script. Do not turn a mentioned concept into a sign."
    ),
    "cvtg-2k": (
        "Treat each displayed string as literal copy. Retain spelling, spaces, case, "
        "digits, punctuation and repetition. Keep each string on its intended surface "
        "with the specified font, color, position or treatment. Preserve stylization "
        "when requested. Do not add sample copy, slogans, credits or watermarks."
    ),
    "longtext": (
        "Map every requested text block to its original region, function and reading "
        "order. Preserve the complete contents including short words, punctuation, "
        "mixed scripts and explicit line divisions. Express line divisions in prose "
        "around the literal spans when possible. Keep headings, body copy, dialogue "
        "and footer distinct. Apply the specified hierarchy, alignment, orientation "
        "and typography to the right block. Avoid adding any text."
    ),
}


DETAIL = (
    "Write a self-contained image description in the trained full-caption style. "
    "Keep all decisions fixed by the brief. In the first two sentences, establish the "
    "medium, the main subject or action and what draws the eye to it. For a photographic "
    "scene, choose a plausible viewpoint and a light source motivated by the setting; "
    "describe how a foreground edge, overlap, contrast or falloff directs attention. "
    "For graphic work, choose a hierarchy using scale, spacing, color or letterforms. "
    "Follow the requested style: quiet diffuse light, frontal layouts and empty space "
    "can be essential when the brief calls for them. In open-ended scenes, use one "
    "coherent visual interpretation. A poster can depict a real scene or use tactile "
    "illustration; preserve the named physical carriers and how they relate in space. "
    "Avoid inventing restrictions such as an empty "
    "venue, uniform illumination, featureless surroundings or a forced flat view. "
    "Establish scale and depth with elements already present. Keep every subject, "
    "action, count and relation readable. Introduce every requested literal early, "
    "verbatim on the correct surface, before optional styling. Quote each literal only "
    "as many times as requested. Later refer to the carrier by name. Then develop specific "
    "textures, light and surroundings that support the focal point. No generic camera "
    "jargon, invented lettering, added focal subjects or repeated quality claims."
)
REPAIR_DETAIL = (
    "Aim around 230–290 English words for a scene that supports this level of detail. "
    "Preserve a sparse scene with fewer words when further detail would invent content. "
    "Allow a dense brief more space for its literal strings and constraints."
)
REVIEW_DETAIL = (
    "Review fidelity first. Also reject an unsupported decision that materially flattens "
    "or empties the requested scene, hides an action, or turns physical carriers into "
    "interchangeable labels. Preserve intentionally spare or flat designs. Accept a "
    "faithful caption with a clear focal point and concrete visual relationships; "
    "never require dramatic lighting, a crowd or decorative props."
)


TEXT_DETAIL_V1 = (
    "Use the full-caption style of the supervised image descriptions. Open with the "
    "medium, overall framing and all primary subjects together. Develop the composition "
    "from one region to the next. Tie every detail to something visible: a specific "
    "surface catching light, the edges or texture of a named object, the direction "
    "of a gesture, or the spacing between two elements. Cover each named subject "
    "before dwelling on secondary details. For lettering, connect each exact string "
    "to its own location, surface, relative scale, hierarchy and contrast. Keep the "
    "important objects and text legible in the requested field of view. Use the final "
    "sentences for surrounding space, lighting and material detail that adds new "
    "information. Vary the emphasis to fit the actual scene. Avoid speculation about "
    "equipment, repeated summaries, unrequested props or incidental writing."
)
TEXT_REVIEW_V1 = (
    "Check both fidelity and descriptive coverage. Flag a draft if it spends its detail "
    "budget repeating the mood, naming camera techniques, or describing only one object "
    "while another requested subject, relation or text region remains underdescribed. "
    "Accept a concise, fully specified simple scene. Judge substantive coverage rather "
    "than a fixed word count."
)


TEXT_PROFILES_V1 = {"cvtg-2k-detail": "cvtg-2k", "longtext-detail": "longtext"}


def with_profile(formatter, rule, detail, composition=DETAIL):
    """Add the rubric only when the selected review or repair formatter tokenizes."""
    @wraps(formatter)
    def format_messages(tokenizer, item, effort):
        class ProfileTokenizer:
            def apply_chat_template(self, messages, **kwargs):
                system, *rest = messages
                if system['role'] != 'system':
                    raise ValueError('Expected upstream reviewer or repair system message')
                updated = dict(system, content=' '.join((COMMON, rule, composition, detail)) + '\n' + system['content'])
                return tokenizer.apply_chat_template([updated, *rest], **kwargs)
        return formatter(ProfileTokenizer(), item, effort)
    return format_messages


def single_paragraph(text, original):
    """Join plain prose paragraphs, preserving structured output for rejection."""
    if "\n" in original or "\n\n" not in text:
        return text
    paragraphs = re.split(r"\n[ \t]*\n+", text.strip())
    if all(p and p[0].isalpha() and "\n" not in p and p.rstrip().endswith((".", "!", "?"))
           for p in paragraphs):
        return " ".join(p.strip() for p in paragraphs)
    return text


def review_constraints(check):
    # A pair of sweeping exclusions can turn an open brief into a sterile layout.
    # Explicit choices of flat illustration, shadowless lighting etc. take precedence.
    @wraps(check)
    def reason(original, caption, cut):
        result = check(original, caption, cut)
        if result or re.search(r"\b(?:flat|vector|abstract|minimalist|shadowless|orthographic|schematic|diagram|silhouette|uniform lighting)\b", original, re.I):
            return result
        exclusions = (
            r"no (?:camera angle or )?perspective", r"no (?:natural )?light direction",
            r"no (?:real[- ]world|physical) environment", r"no (?:depth|shadows)",
        )
        if sum(bool(re.search(p, caption, re.I)) and re.search(p, original, re.I) is None
               for p in exclusions) >= 2:
            return "unsupported visual restrictions; choose a composition suited to the original brief"
        return None
    return reason


def normalize_repair(generator, retry_lettering=True):
    @wraps(generator)
    def generate(model, tokenizer, prompts, limit, formatter, effort, budget, stage):
        from refinement import lettering, rejection_reason
        results = list(generator(model, tokenizer, prompts, limit, formatter, effort, budget, stage))
        retries, indices = [], []
        for i, (prompt, (text, cut, tokens)) in enumerate(zip(prompts, results, strict=True)):
            if not isinstance(prompt, dict) or "correction" not in prompt or "brief_user_prompt" not in prompt:
                continue
            original = prompt["brief_user_prompt"]
            text = single_paragraph(text, original)
            results[i] = (text, cut, tokens)
            if retry_lettering and rejection_reason(original, text, cut) == "changed display lettering":
                requested = json.dumps(lettering(original), ensure_ascii=False)
                correction = ("Write the whole caption from the brief. Mention each displayed string "
                              "once for each occurrence in this list, exactly as written: " + requested +
                              ". Describe each carrier and its wording together; later refer only to the carrier.")
                retries.append(dict(prompt, correction=correction))
                indices.append(i)
        if retries:
            fixed = generator(model, tokenizer, retries, limit, formatter, effort, budget, stage + " · 字串复核")
            for i, (text, cut, tokens) in zip(indices, fixed, strict=True):
                results[i] = (single_paragraph(text, prompts[i]["brief_user_prompt"]), cut, tokens)
        yield from results
    return generate


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--bench', choices=(*PROFILES, *TEXT_PROFILES_V1), required=True)
    args, rest = parser.parse_known_args()
    root = Path(os.environ.get('MODEL_EXP_ROOT', '/home/jovyan/pfs/users/zhanqian.wu/code/model_exp'))
    sys.path.insert(0, str(root / 'pe'))
    import inference
    legacy = args.bench in TEXT_PROFILES_V1
    rule = PROFILES[TEXT_PROFILES_V1.get(args.bench, args.bench)]
    detail = TEXT_DETAIL_V1 if legacy else DETAIL
    previous_check, previous_repair = inference.check_prefix, inference.repair_prefix
    inference.check_prefix = with_profile(previous_check, rule, TEXT_REVIEW_V1 if legacy else REVIEW_DETAIL, detail)
    inference.repair_prefix = with_profile(previous_repair, rule, REPAIR_DETAIL, detail)
    sys.argv[1:] = rest
    check, previous = inference.rejection_reason, inference.generate
    if not legacy:
        inference.rejection_reason = review_constraints(check)
    inference.generate = normalize_repair(previous, retry_lettering=not legacy)
    try:
        inference.main()
    finally:
        inference.generate = previous
        inference.rejection_reason = check
        inference.check_prefix, inference.repair_prefix = previous_check, previous_repair


if __name__ == '__main__':
    main()
