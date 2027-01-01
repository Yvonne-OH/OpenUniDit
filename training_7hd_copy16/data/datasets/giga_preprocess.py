"""Offline normalization only. Training never extracts nested caption JSON."""
from __future__ import annotations

import json
import os
from pathlib import Path
import uuid

VERSION = b"1"


def extract_caption_pair(row):
    def text(value):
        return value if isinstance(value, str) and value.strip() else None
    long, short = text(row.get("caption")), text(row.get("caption_medium"))
    if long and short:
        return long, short
    metadata = row.get("metadata_json")
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            metadata = None
    captions = metadata.get("captions") if isinstance(metadata, dict) else None
    pair = captions.get("caption") if isinstance(captions, dict) else None
    if isinstance(pair, dict):
        long = long or text(pair.get("long"))
        short = short or text(pair.get("medium"))
    return long, short


def raw_identity(raw, raw_stat=None):
    s = raw_stat or raw.stat()
    return json.dumps([raw.name, s.st_size, s.st_mtime_ns]).encode()


def normalized_is_current(raw, target, raw_stat=None):
    import pyarrow.parquet as pq
    if not target.is_file():
        return False
    try:
        pf = pq.ParquetFile(target)
        meta = pf.schema_arrow.metadata or {}
        return (meta.get(b"giga_caption_version") == VERSION
                and meta.get(b"giga_input") == raw_identity(raw, raw_stat)
                and {"caption", "caption_medium", "w", "h", "images"}.issubset(pf.schema_arrow.names))
    except (OSError, ValueError):
        return False


def prepare_one(raw):
    """Write/readback/rename a compact normalized sidecar, leaving originals intact."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    raw = Path(raw)
    target = raw.parent / "parquet_train" / raw.name
    tar = raw.with_suffix(".tar")
    if not tar.is_file():
        return {"path": str(raw), "status": "pending_tar"}
    before = raw_identity(raw)
    if normalized_is_current(raw, target):
        return {"path": str(raw), "status": "current"}
    pf = pq.ParquetFile(raw)
    required = {"w", "h", "images"}
    if not required.issubset(pf.schema_arrow.names):
        raise ValueError(f"Missing required columns: {raw}: {required - set(pf.schema_arrow.names)}")
    want = ("id", "caption", "caption_medium", "metadata_json", "w", "h", "images", "sha256")
    table = pf.read(columns=[x for x in want if x in pf.schema_arrow.names])
    long, short, filled_long, filled_short, missing = [], [], 0, 0, 0
    tar_size = tar.stat().st_size
    for row in table.to_pylist():
        a, b = extract_caption_pair(row)
        long.append(a)
        short.append(b)
        filled_long += int(bool(a) and not (isinstance(row.get("caption"), str) and row["caption"].strip()))
        filled_short += int(bool(b) and not (isinstance(row.get("caption_medium"), str) and row["caption_medium"].strip()))
        missing += int(not a or not b)
        images = row.get("images")
        if not isinstance(images, list) or len(images) != 1:
            raise ValueError(f"Expected one image per row: {raw}")
        image = images[0]
        if (image.get("shard") or tar.name) != tar.name:
            raise ValueError(f"Unexpected TAR reference: {raw}: {image.get('shard')}")
        off, size = image.get("off"), image.get("size")
        if type(off) is not int or type(size) is not int or off < 0 or size <= 0:
            raise ValueError(f"Invalid TAR offset/size: {raw}")
        if off + size > tar_size:
            return {"path": str(raw), "status": "pending_tar_bytes"}
    # Preserve image identity, dimensions, offsets and row order. Only the two
    # caption columns are normalized; JSON is excluded from the training index.
    output = {c: table[c] for c in ("id", "w", "h", "images", "sha256") if c in table.column_names}
    output["caption"] = pa.array(long, type=pa.string())
    output["caption_medium"] = pa.array(short, type=pa.string())
    normalized = pa.table(output).replace_schema_metadata({
        b"giga_caption_version": VERSION, b"giga_input": before,
        b"giga_caption_stats": json.dumps({"rows": table.num_rows, "missing_pair": missing,
                                            "filled_long": filled_long, "filled_short": filled_short}).encode()})
    if raw_identity(raw) != before:
        return {"path": str(raw), "status": "input_changed"}
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    try:
        pq.write_table(normalized, tmp, compression="zstd")
        check = pq.read_table(tmp)
        if not normalized.equals(check, check_metadata=True):
            raise RuntimeError(f"Normalized Parquet readback mismatch: {raw}")
        if raw_identity(raw) != before:
            return {"path": str(raw), "status": "input_changed"}
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return {"path": str(raw), "status": "written", "rows": table.num_rows,
            "missing_pair": missing, "filled_long": filled_long, "filled_short": filled_short,
            "output_bytes": target.stat().st_size}
