"""Write offline UTF-8 galleries from validation PNGs and JSON sidecars."""
import argparse
from html import escape
import json
import os
from pathlib import Path
import re
import shutil
import textwrap
from urllib.parse import quote
import uuid


CATEGORIES = {
    "people": "人物",
    "edit": "图像编辑",
    "typography": "文字",
    "counting": "计数",
    "spatial_relations": "空间关系",
}
TITLES = {"validation_fixed": "固定题库验证", "validation": "训练样本验证"}
STEP_NAME = re.compile(r"step-(\d+)")
CSS = """
:root{color-scheme:light;--ink:#202833;--muted:#53616e;--line:#dee4eb;--paper:#fff;--brand:#164f7c}
*{box-sizing:border-box}
body{margin:0;background:#f2f5f8;color:var(--ink);font:16px/1.58 system-ui,"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif}
main{max-width:1440px;margin:auto;padding:clamp(18px,4vw,52px)}
header{margin:0 0 24px}h1{margin:.25em 0;font-size:clamp(1.6rem,4vw,2.6rem);line-height:1.2}
h2,h3,p{margin:0}a{color:var(--brand)}a:focus-visible,summary:focus-visible{outline:3px solid #89b8db;outline-offset:4px}
.meta{color:var(--muted);font-size:.875rem;font-variant-numeric:tabular-nums}
.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:18px}
.card,details,.steps a{background:var(--paper);border:1px solid var(--line);border-radius:12px}
.card{min-width:0;overflow:hidden}.card-body{padding:15px}.caption{margin-top:10px;white-space:pre-wrap;overflow-wrap:anywhere}
.crop{display:block;position:relative;overflow:hidden;background:#17222c}.crop img{display:block;position:absolute;width:100%;height:auto}
.pair{display:grid;grid-template-columns:1fr 1fr;text-align:center;padding:4px;background:#eef3f7;font-size:.8rem}
details{margin-bottom:14px;padding:12px}summary{cursor:pointer;font-weight:650}details .gallery{margin-top:12px}
.steps{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:12px;padding:0;list-style:none}
.steps a{display:block;padding:14px;text-decoration:none}.steps a:hover{background:#e5eef8}
"""


def _document(title, body):
    return (
        '<!doctype html>\n<html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>{escape(title)}</title><style>{CSS}</style></head>'
        f'<body><main>{body}</main></body></html>\n'
    )


def _write_html(path, title, body):
    return _write_text(path, _document(title, body))


def _write_text(path, content):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return default


def _step_number(path):
    match = STEP_NAME.fullmatch(path.name)
    return int(match[1]) if match else -1


def _image_rows(meta, has_input):
    raw_prompts = meta.get("raw_prompts") or meta.get("prompts") or []
    formatted = meta.get("prompts") or raw_prompts
    offsets = meta.get("grid_row_offsets")
    height, width = map(int, meta["pixel_size"])
    if min(height, width) <= 0:
        raise ValueError("Invalid validation pixel size")
    grid_width = int(meta.get("grid_width", 2 * width + 8 if has_input else width))
    prior_end = 0
    for i, prompt in enumerate(raw_prompts[:8]):
        if offsets is None:
            # Historical PNGs have a Pillow prompt banner and an INPUT/GEN label.
            lines = textwrap.wrap(str(formatted[i]), width=60) or [""]
            top = prior_end + 14 * len(lines) + 8 + 20
            prior_end = top + height + 4
        else:
            top = int(offsets[i])
        yield str(prompt), grid_width, height, top


def _publish_assets(preview, source, rows):
    image = preview / "images" / source.name
    if not image.exists() or not image.samefile(source):
        temporary = image.with_name(f".{image.name}.{uuid.uuid4().hex}.tmp")
        try:
            try:
                os.link(source, temporary)
            except OSError:
                shutil.copyfile(source, temporary)
            os.replace(temporary, image)
        finally:
            temporary.unlink(missing_ok=True)
    path = preview / "prompts" / f"{source.stem}.txt"
    _write_text(path, "\n\n".join(f"{i}. {row[0]}" for i, row in enumerate(rows, 1)) + "\n")
    return f"images/{quote(image.name)}", f"prompts/{quote(path.name)}"


def _card(source, prompt_file, label, prompt, width, height, top, *, has_input=False, meta="", refs=0):
    pair = '<div class="pair" aria-hidden="true"><span>输入图</span><span>生成图</span></div>' if has_input else ""
    alt = f"{label} 输入图与生成图" if has_input else f"{label} 生成图"
    if refs:
        labels = [f"参考图 {i+1}" for i in range(refs)] + ["目标图", "生成图"]
        pair = (f'<div class="pair" style="grid-template-columns:repeat({len(labels)},1fr)">' +
                "".join(f"<span>{x}</span>" for x in labels) + "</div>")
        alt = f"{label} " + "、".join(labels)
    return (
        f'<article class="card">{pair}'
        f'<a class="crop" href="{source}" style="aspect-ratio:{width}/{height}">'
        f'<img src="{source}" alt="{escape(alt)}" loading="lazy" style="top:{-100 * top / height:.6f}%"></a>'
        f'<div class="card-body"><h3>{escape(label)}</h3><p class="meta">{escape(meta)}</p>'
        f'<p class="caption">{escape(prompt)}</p>'
        f'<a class="meta" href="{prompt_file}">查看文本</a></div></article>'
    )


def _fixed_preview(step_dir, preview):
    plan = _read_json(step_dir / "cases.json", [])
    if not plan:
        plan = [{"id": path.stem} for path in sorted(step_dir.glob("*.png"))]
    cards = []
    ready = 0
    for case in plan:
        case_id = case["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", case_id):
            continue
        png = case_id + ".png"
        meta = _read_json(step_dir / (case_id + ".json"), {})
        if not meta.get("pixel_size") or not (step_dir / png).is_file():
            cards.append(f'<article class="card card-body"><h3>{escape(case_id)}</h3>'
                         f'<p class="meta">未生成</p><p class="caption">{escape(case.get("prompt", ""))}</p></article>')
            continue
        category = CATEGORIES.get(case.get("category"), case.get("category", ""))
        row_label = f"{category} · {case_id}" if category else case_id
        settings = f"seed {meta['seed']:,}" if type(meta.get("seed")) is int else ""
        refs = len(meta.get("reference_previews", [])) if "grid_width" in meta else 0
        rows = list(_image_rows(meta, has_input=bool(meta.get("reference_previews"))))
        image, text = _publish_assets(preview, step_dir / png, rows)
        for prompt, width, height, top in rows:
            cards.append(_card(image, text, row_label, prompt, width, height, top, meta=settings, refs=refs))
            ready += 1
    return f'<p class="meta">{ready} / {len(plan)} 道题已生成</p>', '<div class="gallery">' + "".join(cards) + "</div>"


def _rank_preview(step_dir, preview):
    ranks = []
    paths = [(int(match[1]), path) for path in step_dir.glob("rank*.json")
             if (match := re.fullmatch(r"rank(\d+)", path.stem))]
    for rank, path in sorted(paths):
        meta = _read_json(path, {})
        image = path.with_suffix(".png")
        if not meta.get("pixel_size") or not image.is_file():
            continue
        rows = list(_image_rows(meta, has_input=True))
        source, text = _publish_assets(preview, image, rows)
        cards = [_card(source, text, f"样本 {i}", prompt, width, height, top, has_input=True,
                       refs=len(meta.get("reference_previews", [])) if "grid_width" in meta else 0)
                 for i, (prompt, width, height, top) in enumerate(rows, 1)]
        opened = " open" if not ranks else ""
        ranks.append(f'<details{opened}><summary>Rank {rank} · {len(cards)} 张</summary>'
                     f'<div class="gallery">{"".join(cards)}</div></details>')
    return f'<p class="meta">{len(ranks)} 个 rank 已保存</p>', "".join(ranks)


def write_step_preview(step_dir):
    """Publish a portable directory of images, UTF-8 prompts and a preview page."""
    step_dir = Path(step_dir)
    group = step_dir.parent.name
    step = _step_number(step_dir)
    if group not in TITLES or step < 0:
        raise ValueError(f"Invalid validation step directory: {step_dir}")
    preview = step_dir / "preview"
    (preview / "images").mkdir(parents=True, exist_ok=True)
    (preview / "prompts").mkdir(exist_ok=True)
    summary, cards = (_fixed_preview if group == "validation_fixed" else _rank_preview)(step_dir, preview)
    title = f"{TITLES[group]} · Step {step:,}"
    body = f'<header><a href="../../index.html">所有验证步</a><h1>{title}</h1>{summary}</header>{cards}'
    return _write_html(preview / "index.html", title, body)


def write_preview_index(root):
    root = Path(root)
    steps = sorted((p for p in root.iterdir() if _step_number(p) >= 0 and (p / "preview" / "index.html").is_file()),
                   key=_step_number, reverse=True)
    title = TITLES[root.name]
    links = "".join(f'<li><a href="{quote(p.name)}/preview/index.html">Step {_step_number(p):,}</a></li>'
                    for p in steps)
    body = f'<header><h1>{title}</h1><p class="meta">{len(steps)} 个验证步</p></header><ul class="steps">{links}</ul>'
    return _write_html(root / "index.html", title, body)


def log_validation_preview(step_dir, logger):
    try:
        step_dir = Path(step_dir)
        if step_dir.is_dir():
            page = write_step_preview(step_dir)
            write_preview_index(step_dir.parent)
            logger.info("Validation HTML → %s", page)
    except Exception:
        logger.warning("Validation HTML 生成失败，训练继续", exc_info=True)


def main():
    parser = argparse.ArgumentParser(description="Regenerate UTF-8 preview pages for existing validation results")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    if not args.output_dir.is_dir():
        parser.error(f"Output directory does not exist: {args.output_dir}")
    for group in TITLES:
        root = args.output_dir / group
        if not root.is_dir():
            continue
        for step_dir in sorted(root.iterdir(), key=_step_number):
            if step_dir.is_dir() and _step_number(step_dir) >= 0:
                write_step_preview(step_dir)
        print(write_preview_index(root))


if __name__ == "__main__":
    main()
