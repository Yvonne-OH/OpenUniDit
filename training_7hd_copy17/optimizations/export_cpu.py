"""CPU-only exporter for immutable, trusted ZeRO-2 model snapshots."""
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import sys
import traceback
import uuid

import torch
from safetensors.torch import save_file
from zero2_ema import read_partition


def sync(path):
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def replace_text(path, value):
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    try:
        tmp.write_text(value)
        sync(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def merge(directory, layout, spec, module):
    world = spec["world"]
    if hashlib.sha256(json.dumps(layout).encode()).hexdigest() != spec["layout"]:
        raise ValueError("EMA layout mismatch")
    groups = [torch.empty(size * world, dtype=torch.bfloat16, device="cpu") for size, _ in layout]
    for rank in range(world):
        for flat, part in zip(groups, read_partition(directory, rank, spec, layout), strict=True):
            flat.view(world, -1)[rank].copy_(part)
    output = {}
    for flat, (_, entries) in zip(groups, layout, strict=True):
        offset = 0
        for name, shape, numel in entries:
            if name in output or numel != math.prod(shape) or tuple(shape) != tuple(module[name].shape):
                raise ValueError(f"bad EMA entry {name}")
            output[name] = flat.narrow(0, offset, numel).view(shape)
            offset += numel
    for name, tensor in module.items():
        output.setdefault(name, tensor)
    return output


def publish_pair(base, directory, manifest, module, metadata):
    spec = manifest["spec"]
    name = f'step-{spec["step"]:08d}.safetensors'
    pairs = base / ".pairs"
    pairs.mkdir(exist_ok=True)
    dest = pairs / spec["generation"]

    def install_links():
        for kind in ("weights", "ema"):
            link = base / kind / name
            link.parent.mkdir(exist_ok=True)
            target = Path("..") / ".pairs" / dest.name / (kind + ".safetensors")
            try:
                link.symlink_to(target)
            except FileExistsError:
                if not link.is_symlink() or link.readlink() != target:
                    raise ValueError(f"refusing mixed generation at {link}")

    if dest.exists():
        if not all((dest / (kind + ".safetensors")).is_file() for kind in ("weights", "ema")):
            raise ValueError("published pair damaged")
        install_links()
        return
    stage = pairs / ("." + dest.name + ".pending")
    stage.mkdir(exist_ok=True)
    try:
        weights = stage / "weights.safetensors"
        save_file(module, str(weights), metadata=metadata)
        sync(weights)
        averaged = merge(directory, manifest["layout"], spec, module)
        ema = stage / "ema.safetensors"
        save_file(averaged, str(ema), metadata=dict(format="pt", step=metadata["step"],
                  ema=json.dumps(spec), giga_semantic_metadata=metadata["giga_semantic_metadata"]))
        sync(ema)
        # Keep glob-visible dangling links confined to the final rename window.
        install_links()
        stage.rename(dest)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def export(directory):
    base = directory.parent.parent
    manifest = json.loads((directory / "export-v1.json").read_text())
    spec = manifest["spec"]
    step = spec["step"]
    generation = spec["generation"]
    if uuid.UUID(hex=generation).hex != generation or directory.name != f"step-{step}" or spec["version"] != 1:
        raise ValueError("invalid export identity")
    done = directory / "export.done"
    if done.exists() and done.read_text() == generation:
        return
    for name, stamp in manifest["files"].items():
        stat = (directory / name).stat()
        if [stat.st_size, stat.st_mtime_ns] != stamp:
            raise ValueError(f"changed snapshot {name}")
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ds = torch.load(directory / "mp_rank_00_model_states.pt", mmap=True,
                        map_location="cpu", weights_only=True)
    cursor = json.dumps(ds["data_cursor"], sort_keys=True)
    if (ds["zero2_ema"] != spec or ds["step"] != step or ds["global_steps"] != step
            or ds["dp_world_size"] != spec["world"] or "lr_scheduler" not in ds
            or hashlib.sha256(cursor.encode()).hexdigest() != manifest["cursor_sha256"]):
        raise ValueError("DS identity or cursor mismatch")
    progress = {k: ds[k] for k in ("step", "samples_seen", "data_cursor", "giga_semantic_metadata")}
    metadata = dict(format="pt", step=str(step), samples_seen=str(ds["samples_seen"]),
                    data_cursor=cursor, giga_semantic_metadata=json.dumps(ds["giga_semantic_metadata"], sort_keys=True))
    module = dict(ds["module"])
    publish_pair(base, directory, manifest, module, metadata)
    latest = base / "weights/latest.pt"
    sidecar = latest.with_suffix(".json")
    # An old retry must never roll the compatibility alias backwards.
    if not sidecar.exists() or json.loads(sidecar.read_text())["step"] <= step:
        tmp = latest.with_name(f".latest-{generation}.tmp")
        try:
            torch.save(module, tmp)
            sync(tmp)
            stat = tmp.stat()
            progress["weights_stamp"] = [stat.st_size, stat.st_mtime_ns]
            replace_text(sidecar, json.dumps(progress, sort_keys=True))
            tmp.replace(latest)
        finally:
            tmp.unlink(missing_ok=True)
    replace_text(done, generation)


def main(paths):
    os.nice(10)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # Include mmap, import footprint and serialization buffers in a hard ceiling.
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = 48 << 30
    resource.setrlimit(resource.RLIMIT_AS, (limit if hard < 0 else min(limit, hard), hard))
    failed = False
    for directory in map(Path, paths):
        try:
            with (directory.parent.parent / ".export.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                export(directory)
            print("EXPORT_DONE", directory, "maxrss_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        except Exception:
            print("EXPORT_FAILED", directory, file=sys.stderr)
            traceback.print_exc()
            failed = True
        gc.collect()
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
