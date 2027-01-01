"""Ordered before-image conditions and one after-image target from edit TAR/Parquet."""
import bisect
import hashlib
import io
import json
import logging
import math
import os
import random
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import pyarrow.parquet as pq
import torch

from data.datasets.image_database import collate_image_batch


def split_edit(row):
    prompt = row["edit_prompt"]
    members = row["images"]
    if isinstance(members, str):
        members = json.loads(members)
    refs, targets = [], []
    for member in members:
        role = Path(member["id"]).stem.rsplit("__", 1)[-1]
        if role == "img_after":
            targets.append(member)
        elif re.fullmatch(r"img_before(?:_?[0-9]+)?", role):
            refs.append(member)
        else:
            raise ValueError(f"Unrecognized edit member {role}")
    if not isinstance(prompt, str) or not prompt.strip() or not refs or len(targets) != 1:
        raise ValueError("Expected an instruction, ordered before images and one after image")
    return prompt.strip(), refs, targets[0]


def image_pixels(im, long_edge, multiple, *, target_size=None):
    """Resize on the VAE grid. target_size is the final output (width, height)."""
    im = ImageOps.exif_transpose(im).convert("RGB")
    scale = min(1., long_edge / max(im.size))
    if target_size is not None:
        width, height = (n // multiple * multiple for n in target_size)
        if min(width, height) < multiple:
            raise ValueError(f"Target {target_size} is smaller than the {multiple}-pixel grid")
        scale = min(scale, width / im.width, height / im.height)
    size = tuple(max(multiple, round(n * scale / multiple) * multiple) for n in im.size)
    array = np.asarray(im.resize(size, Image.Resampling.LANCZOS), dtype=np.float32)
    return (array.transpose(2, 0, 1)[:, None] / 127.5 - 1).copy()


@torch.no_grad()
def encode_references(vae, references, mean, inv_std, dtype):
    result = []
    for reference in references:
        if reference["modality"] != "image":
            raise ValueError(f"Unsupported reference modality: {reference['modality']}")
        item = torch.as_tensor(reference["pixels"], device=mean.device, dtype=next(vae.parameters()).dtype)
        latent = vae.encode(item).latent_dist.mode()
        result.append(((latent - mean) * inv_std).to(dtype))
    return result


def build_manifest(cfg):
    root = Path(cfg["edit_database_path"])
    entries = []
    for source in cfg["edit_sources"]:
        files = sorted((root / source / "parquet").glob("*.parquet"))
        if not files:
            raise FileNotFoundError(root / source / "parquet")
        for file in files:
            stat = file.stat()
            entries.append((str(file.relative_to(root)), stat.st_size, stat.st_mtime_ns))
    digest = hashlib.sha256(json.dumps([str(root), entries]).encode()).hexdigest()
    cache = Path(cfg["index_cache_dir"])
    cache.mkdir(parents=True, exist_ok=True)
    manifest = cache / f"edit-shards-{digest}.json"
    if not manifest.exists():
        def describe(entry):
            name = entry[0]
            meta = pq.read_metadata(root / name)
            return name, meta.num_rows
        with ThreadPoolExecutor(24) as pool:
            rows = list(pool.map(describe, entries))
        with tempfile.NamedTemporaryFile("w", dir=cache, delete=False) as f:
            json.dump(rows, f)
        os.replace(f.name, manifest)
    return manifest


def fixed_edit_batch(cfg, case):
    root = Path(cfg["dataset"]["edit_database_path"])
    table = pq.ParquetFile(root / case["source"] / "parquet" / case["shard"]).read(
        columns=["id", "edit_prompt", "images"])
    rows = table.slice(case["row"], 1).to_pylist()
    if not rows or str(rows[0]["id"]) != case["sample_id"] or rows[0]["edit_prompt"].strip() != case["prompt"]:
        raise ValueError(f"Fixed edit validation record changed: {case['id']}")
    multiple = 16 * math.lcm(*cfg["model"]["patch_size"][1:])
    return decode_edit_row(root, case["source"], rows[0], cfg["dataset"]["long_edge"], multiple)


def decode_edit_row(root, source, row, edge, multiple):
    prompt, refs, target = split_edit(row)

    def pixels(member, target_size=None):
        shard = root / source / member["shard"]
        with shard.open("rb") as f:
            f.seek(member["off"])
            data = f.read(member["size"])
        with Image.open(io.BytesIO(data)) as im:
            return image_pixels(im, edge, multiple, target_size=target_size)

    target_pixels = pixels(target)
    h, w = target_pixels.shape[-2:]
    batch = collate_image_batch([dict(pixel_values=target_pixels, caption=prompt,
        is_edit=True, source=source, sample_id=row["id"], bucket=f"{w}x{h}",
        width=w, height=h, image_path=target["id"], input_image_path=refs[0]["id"])])
    batch["references"] = [dict(modality="image", id=m["id"], pixels=pixels(m, (w, h))[None]) for m in refs]
    batch["sample_metadata"][0]["references"] = [
        {"slot": i, "modality": "image", "id": m["id"]} for i, m in enumerate(refs, 1)
    ]
    return batch

class EditRows:
    """Global row ordinal maps to a shuffled chunk, then a physical Parquet row."""
    def __init__(self, cfg, manifest, seed, multiple=16, heldout=()):
        self.root = Path(cfg["edit_database_path"])
        self.edge = cfg["long_edge"]
        self.multiple = multiple
        self.retries = int(cfg.get("max_retries", 16))
        self.seed = seed
        chunks = []
        exclusions = {}
        for case in heldout:
            name = f"{case['source']}/parquet/{case['shard']}"
            exclusions.setdefault(name, set()).add(case["row"])
        for name, count in json.loads(Path(manifest).read_text()):
            first = 0
            for stop in sorted(exclusions.get(name, ())) + [count]:
                if not first <= stop <= count:
                    raise ValueError(f"Invalid held-out row in {name}: {stop}")
                for start in range(first, stop, 64):
                    chunks.append((name, start, min(64, stop - start)))
                first = stop + 1
        random.Random(seed).shuffle(chunks)
        self.chunks = chunks
        self.ends = np.cumsum([c[2] for c in chunks])
        if not chunks:
            raise ValueError("Empty edit manifest")
        self.signature = (Path(manifest).stem, seed, self.edge, self.multiple)

        if exclusions:
            holdout = sorted((name, sorted(indices)) for name, indices in exclusions.items())
            self.signature += (hashlib.sha256(json.dumps(holdout).encode()).hexdigest(),)

    @lru_cache(maxsize=4)
    def _table(self, name):
        return pq.ParquetFile(self.root / name).read(columns=["id", "edit_prompt", "images"])

    def read(self, ordinal):
        length = int(self.ends[-1])
        epoch, index = divmod(ordinal, length)
        index = (index + epoch * 104729) % length
        chunk = bisect.bisect_right(self.ends, index)
        name, start, _ = self.chunks[chunk]
        start += index - (int(self.ends[chunk-1]) if chunk else 0)
        row = self._table(name).slice(start, 1).to_pylist()[0]
        return decode_edit_row(self.root, Path(name).parts[0], row, self.edge, self.multiple)

    def batch(self, ordinal):
        for attempt in range(self.retries):
            try:
                return self.read(ordinal + attempt * 104729)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                logging.getLogger("giga_exp").warning("Invalid edit row ordinal=%d retry=%d: %s", ordinal, attempt, exc)
        raise RuntimeError(f"No readable edit example for ordinal {ordinal}")


class ReferenceMix:
    def __init__(self, cfg, rows, saved, step):
        self.rows = rows
        weights = cfg["task_sample_weights"]
        self.fraction = weights["ref2i"] / sum(weights.values())
        if set(weights) != {"t2i", "ref2i"} or min(weights.values()) <= 0 or not 0 < self.fraction < 1:
            raise ValueError("Both task_sample_weights must be positive")
        self.signature = [*rows.signature, self.fraction]
        if step and (not saved or saved["signature"] != self.signature):
            raise ValueError("Incompatible or missing reference-mix cursor")
        self.seen = saved["samples"] if saved else 0

    def wants_edit(self, total, edits):
        return edits < self.fraction * total

    def state_dict(self):
        return {"signature": self.signature, "samples": self.seen}
